#!/usr/bin/env python3
"""Serve one Hugging Face chat model through a small OpenAI-compatible HTTP API.

Usage:
    python server.py --model <hub repo id or local folder> [--host 127.0.0.1] [--port 8765]
                     [--device auto|cuda|mps|cpu] [--max-new-tokens 512]

How it works, top to bottom:
  1. Load the model with transformers. A repo that contains adapter_config.json is a PEFT
     adapter: its base model is loaded first and the adapter is applied on top of it.
  2. Answer GET /health, GET /v1/models and POST /v1/chat/completions (streamed or not).
  3. Fit every chat request into the model's real context window before generating. Chat
     clients such as OpenClaw assume far more context than small models have, so the server
     drops the oldest turns (and, only if it must, trims the system prompt) instead of failing.

One reply is generated at a time. HTTP is served by the Python standard library alone.
Request fields the server does not use (tools, stop, and so on) are accepted and ignored.
"""
import argparse
import json
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import transformers
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from peft import PeftModel
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer,
                          StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer)

# Defaults and limits, each named once.
DEFAULT_HOST = "127.0.0.1"           # local only: the server has no authentication
DEFAULT_PORT = 8765
DEFAULT_MAX_NEW_TOKENS = 512
FALLBACK_CONTEXT_WINDOW = 32768      # used when neither the config nor the tokenizer states a window
MAX_CONTEXT_WINDOW = 32768           # cap, so a model advertising 262k tokens cannot exhaust a laptop
SANE_TOKENIZER_LIMIT = 1_000_000     # tokenizers with no real limit report about 1e30
MAX_REPLY_SHARE = 0.5                # a request may reserve at most half the window for its reply
MAX_BODY_BYTES = 32 * 1024 * 1024
DTYPES = {"cuda": torch.bfloat16, "mps": torch.float16, "cpu": torch.float32}
TOOL_RESULT_PREFIX = "Tool result:\n"
# OpenClaw follows every user message with a second user message holding only a date and time
# zone block. It costs about 48 tokens a turn, it pulled a 1B test model off course, and OpenClaw
# has no setting to turn it off, so a user message that is exactly such a block is skipped.
OPENCLAW_CONTEXT_START = "OpenClaw runtime context:"
OPENCLAW_CONTEXT_END = "End OpenClaw runtime context."


class BadRequest(Exception):
    """A problem with what the client sent; answered with HTTP 400."""


def log(message):
    """Print one timestamped line to the console."""
    print(time.strftime("%H:%M:%S"), message, flush=True)


# ---------------------------------------------------------------- loading the model

def pick_device(requested):
    """Resolve 'auto' to cuda, then mps, then cpu, and refuse a device this machine lacks."""
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available[requested]:
        raise SystemExit(f"error: --device {requested} is not available on this machine")
    return requested


def pick_dtype(device):
    """The number format for this device: DTYPES, except float16 on NVIDIA cards without bfloat16.

    including_emulation=False asks whether the card does bfloat16 natively; older cards (before
    the RTX 30 series) can only emulate it slowly, and float16 works for these models.
    """
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return DTYPES[device]


def read_adapter_config(model_id):
    """Return the repo's adapter_config.json as a dict, or None when the repo is a full model."""
    if Path(model_id).is_dir():
        path = Path(model_id) / "adapter_config.json"
        if not path.is_file():
            return None
    else:
        try:
            path = hf_hub_download(model_id, "adapter_config.json")
        except EntryNotFoundError:
            return None
    return json.loads(Path(path).read_text())


def load_weights(repo, config, device, is_adapter_base):
    """Load the checkpoint with a class that can generate text, on the chosen device and dtype.

    An adapter's base is loaded with the exact class its config declares, because an adapter
    stores its weights under that class's layer names. (Qwen3.5 shows why: adapters for it are
    trained on Qwen3_5ForConditionalGeneration, while AutoModelForCausalLM builds a text-only
    model whose layers are named differently, and the adapter would then silently do nothing.)
    A full model goes through AutoModelForCausalLM, which for a vision-language checkpoint builds
    the lighter text-only model when transformers has one. When it has none, AutoModelForCausalLM
    refuses the config before reading any weights, and the image-text-to-text class is used
    instead, with text input only.
    """
    options = {"dtype": pick_dtype(device), "device_map": device}
    declared = (config.architectures or [None])[0]
    if is_adapter_base and declared and hasattr(transformers, declared):
        return getattr(transformers, declared).from_pretrained(repo, **options)
    try:
        return AutoModelForCausalLM.from_pretrained(repo, **options)
    except ValueError as causal_error:
        try:
            return AutoModelForImageTextToText.from_pretrained(repo, **options)
        except ValueError:
            raise causal_error from None  # neither class fits: report the first, clearer error


def check_adapter_applied(model):
    """Refuse to serve a LoRA adapter whose weights matched none of the base model's layers.

    LoRA starts every B matrix at zero, and PEFT only prints a warning when an adapter's weight
    names do not fit the model. All-zero B matrices therefore mean the replies would really come
    from the bare base model. Other adapter types have no B matrices and are not checked.
    """
    b_matrices = [p for name, p in model.named_parameters() if "lora_B" in name]
    if b_matrices and not any(bool(p.detach().abs().sum()) for p in b_matrices):
        raise RuntimeError("the adapter's weights matched none of the base model's layers")


def load_tokenizer(model_id, base_id):
    """Use the picked repo's tokenizer and chat template when it ships them, else the base's."""
    for repo in dict.fromkeys([model_id, base_id]):
        try:
            tokenizer = AutoTokenizer.from_pretrained(repo)
        except Exception:  # this repo ships no usable tokenizer; try the next one
            continue
        if tokenizer.chat_template:
            return tokenizer
    raise RuntimeError("no tokenizer with a chat template was found; this server needs a chat model")


def context_window(config, tokenizer):
    """The number of tokens the model can attend to: from the config, else the tokenizer, capped."""
    for section in (config, getattr(config, "text_config", None)):
        value = getattr(section, "max_position_embeddings", None)
        if isinstance(value, int) and value > 0:
            return min(value, MAX_CONTEXT_WINDOW)
    value = getattr(tokenizer, "model_max_length", None)
    if isinstance(value, int) and 0 < value <= SANE_TOKENIZER_LIMIT:
        return min(value, MAX_CONTEXT_WINDOW)
    return FALLBACK_CONTEXT_WINDOW


def load_model(model_id, device):
    """Load everything needed to chat with `model_id`; return (model, tokenizer, window, description)."""
    adapter = read_adapter_config(model_id)
    base_id = adapter["base_model_name_or_path"] if adapter else model_id
    config = AutoConfig.from_pretrained(base_id)
    model = load_weights(base_id, config, device, is_adapter_base=adapter is not None)
    loaded_class = type(model).__name__
    if adapter:
        model = PeftModel.from_pretrained(model, model_id)
        check_adapter_applied(model)
    model.eval()
    tokenizer = load_tokenizer(model_id, base_id)
    kind = f"adapter on base {base_id}" if adapter else "full model"
    return model, tokenizer, context_window(config, tokenizer), f"{kind}, loaded as {loaded_class}"


# ---------------------------------------------------------------- turning a request into a prompt

def content_text(content):
    """Flatten OpenAI message content (a string, a list of parts, or null) into plain text."""
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):  # parts: keep the text ones, skip images and anything else
        texts = [p if isinstance(p, str) else p.get("text") for p in content if isinstance(p, (str, dict))]
        return "\n".join(t for t in texts if isinstance(t, str))
    raise BadRequest("message content must be a string, a list of parts, or null")


def normalize_messages(raw):
    """Map OpenAI messages onto what every chat template accepts: one system text plus turns.

    system and developer messages merge into one system text; tool results become user turns;
    an assistant message with no text (for example a bare tool call) and a user message that is
    exactly OpenClaw's runtime-context block are dropped; consecutive turns from the same role
    merge into one.
    """
    if not isinstance(raw, list) or not raw:
        raise BadRequest("messages must be a non-empty list")
    system_parts, turns = [], []
    for message in raw:
        if not isinstance(message, dict):
            raise BadRequest("every message must be an object")
        role, text = message.get("role"), content_text(message.get("content"))
        if role in ("system", "developer"):
            system_parts += [text] if text.strip() else []
            continue
        stripped = text.strip()  # whole-message match only; text that merely quotes the phrase stays
        if role == "user" and stripped.startswith(OPENCLAW_CONTEXT_START) and stripped.endswith(OPENCLAW_CONTEXT_END):
            continue
        if role in ("tool", "function"):
            role, text = "user", TOOL_RESULT_PREFIX + text
        elif role not in ("user", "assistant"):
            raise BadRequest(f"unsupported message role: {role!r}")
        if role == "assistant" and not text.strip():
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n\n" + text
        else:
            turns.append({"role": role, "content": text})
    if not turns:
        raise BadRequest("messages must include at least one user message")
    return "\n\n".join(system_parts), turns


def render(tokenizer, system, turns):
    """Apply the model's chat template and return the prompt's token ids."""
    messages = ([{"role": "system", "content": system}] if system else []) + turns
    try:  # enable_thinking switches thinking off where a template knows it; other templates ignore it
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except Exception as err:
        raise BadRequest(f"the model's chat template rejected these messages: {err}") from err
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def cut_tokens(tokenizer, text, count, from_end):
    """Remove `count` tokens from the end (or the start) of `text`."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    shorter = tokenizer.decode(ids[:max(len(ids) - count, 0)] if from_end else ids[count:])
    return shorter if shorter != text else ""  # guarantees progress on odd tokenizations


def fit_prompt(tokenizer, system, turns, budget):
    """Fit the conversation into `budget` tokens; return (prompt ids, notes on what was removed).

    What gives way, in order: the oldest turns (the remaining conversation still starts with a
    user turn), then the end of the system message, then the start of the final message.
    """
    turns, notes = list(turns), []
    ids, dropped = render(tokenizer, system, turns), 0
    while len(ids) > budget and len(turns) > 1:
        turns.pop(0)
        dropped += 1
        while len(turns) > 1 and turns[0]["role"] != "user":
            turns.pop(0)
            dropped += 1
        ids = render(tokenizer, system, turns)
    if dropped:
        notes.append(f"dropped the {dropped} oldest messages")
    cut = 0
    while len(ids) > budget and system:
        cut += len(ids) - budget
        system = cut_tokens(tokenizer, system, len(ids) - budget, from_end=True)
        ids = render(tokenizer, system, turns)
    if cut:
        notes.append(f"cut about {cut} tokens from the end of the system message")
    cut = 0
    while len(ids) > budget:
        if not turns[-1]["content"]:
            raise BadRequest("the context window is too small for this model's chat template")
        cut += len(ids) - budget
        shorter = cut_tokens(tokenizer, turns[-1]["content"], len(ids) - budget, from_end=False)
        turns[-1] = {**turns[-1], "content": shorter}
        ids = render(tokenizer, system, turns)
    if cut:
        notes.append(f"kept only the end of the final message (about {cut} tokens cut)")
    return ids, notes


def number_field(request, name, low, high):
    """Read an optional numeric field and check its range; None when absent."""
    value = request.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise BadRequest(f"{name} must be a number from {low} to {high}")
    return float(value)


def parse_request(body, default_max_new):
    """Validate a chat-completions body and keep only the fields this server uses."""
    try:
        request = json.loads(body)
    except ValueError:
        raise BadRequest("the request body is not valid JSON") from None
    if not isinstance(request, dict):
        raise BadRequest("the request body must be a JSON object")
    system, turns = normalize_messages(request.get("messages"))
    wanted = request.get("max_completion_tokens") or request.get("max_tokens") or default_max_new
    if isinstance(wanted, bool) or not isinstance(wanted, int) or wanted < 1:
        raise BadRequest("max_tokens must be a positive integer")
    options = request.get("stream_options") if isinstance(request.get("stream_options"), dict) else {}
    return {"system": system, "turns": turns, "wanted": wanted,
            "temperature": number_field(request, "temperature", 0, 2), "top_p": number_field(request, "top_p", 0, 1),
            "stream": request.get("stream") is True, "include_usage": options.get("include_usage") is True}


# ---------------------------------------------------------------- generating a reply

class StopOnEvent(StoppingCriteria):
    """Ends generation at the next token once `event` is set (the client has gone)."""

    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.event.is_set(), dtype=torch.bool, device=input_ids.device)


class Reply:
    """One generation running on a worker thread. Iterate it for text pieces, then read the counts."""

    def __init__(self, model, tokenizer, prompt_ids, max_new, settings):
        self.cancel, self.error = threading.Event(), None
        self.prompt_tokens, self.completion_tokens, self.max_new = len(prompt_ids), 0, max_new
        self.streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        inputs = torch.tensor([prompt_ids], device=model.device)
        if settings["temperature"] == 0:  # temperature 0 means greedy decoding
            sampling = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        else:  # fields the request leaves out keep the model's own generation config
            sampling = {"do_sample": True, "temperature": settings["temperature"]} if settings["temperature"] else {}
            sampling.update({"top_p": settings["top_p"]} if settings["top_p"] is not None else {})
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        arguments = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=max_new,
                         streamer=self.streamer, pad_token_id=pad, **sampling,
                         stopping_criteria=StoppingCriteriaList([StopOnEvent(self.cancel)]))
        self.thread = threading.Thread(target=self._generate, args=(model, arguments), daemon=True)
        self.thread.start()

    def _generate(self, model, arguments):
        """Worker thread body: run generate() and record the token count or the error."""
        try:
            output = model.generate(**arguments)
            self.completion_tokens = output.shape[1] - self.prompt_tokens
        except Exception as err:
            self.error = err
            self.streamer.end()  # wake the reader, which would otherwise wait forever

    def __iter__(self):
        """Yield reply text as it is generated."""
        for piece in self.streamer:
            if piece:
                yield piece
        self.thread.join()
        if self.error:
            raise self.error

    def stop(self):
        """Stop generating and wait for the thread to end.

        Safe to call at any time and any number of times: after a reply that finished or whose thread
        raised, the thread has already ended, so setting the event and joining return at once.
        """
        self.cancel.set()
        self.thread.join()

    def finish_reason(self):
        """'length' when the token limit ended the reply, else 'stop'."""
        return "length" if self.completion_tokens >= self.max_new else "stop"

    def usage(self):
        """Token counts in the OpenAI usage shape."""
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens}


# ---------------------------------------------------------------- HTTP

def error_body(message, kind="invalid_request_error"):
    """An error in the shape OpenAI clients expect."""
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


class Handler(BaseHTTPRequestHandler):
    """Answers the three endpoints. Server-wide state lives on the class, set once in main()."""
    state = None  # filled in by main(): model, tokenizer, window, model_id, max_new, lock, ready

    def send_json(self, status, payload):
        """Send a complete JSON response."""
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        """GET /health and GET /v1/models."""
        path, state = self.path.split("?")[0], self.state
        if path == "/health":
            self.send_json(200 if state["ready"] else 503, {"status": "ok" if state["ready"] else "loading"})
        elif path == "/v1/models" and state["ready"]:
            self.send_json(200, {"object": "list", "data": [{
                "id": state["model_id"], "object": "model", "created": state["started"], "owned_by": "local",
                "context_window": state["window"]}]})
        elif path == "/v1/models":
            self.send_json(503, error_body("the model is still loading", "server_error"))
        else:
            self.send_json(404, error_body(f"unknown path: {path}"))

    def do_POST(self):
        """POST /v1/chat/completions: validate, fit into the window, generate, respond."""
        state = self.state
        if self.path.split("?")[0] != "/v1/chat/completions":
            return self.send_json(404, error_body(f"unknown path: {self.path}"))
        if not state["ready"]:
            return self.send_json(503, error_body("the model is still loading", "server_error"))
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise BadRequest("the request body is too large")
            settings = parse_request(self.rfile.read(length), state["max_new"])
            with state["lock"]:  # one generation at a time
                self.answer(settings)
        except BadRequest as err:
            self.send_json(400, error_body(str(err)))
        except Exception as err:  # a bug or out-of-memory must not take the server down
            traceback.print_exc()
            try:
                self.send_json(500, error_body(f"{type(err).__name__}: {err}", "server_error"))
            except OSError:
                pass

    def answer(self, settings):
        """Fit the prompt into the real window, then generate and send the reply."""
        state = self.state
        window, tokenizer = state["window"], state["tokenizer"]
        reserve = min(settings["wanted"], int(window * MAX_REPLY_SHARE))
        prompt_ids, notes = fit_prompt(tokenizer, settings["system"], settings["turns"], window - reserve)
        max_new = min(settings["wanted"], window - len(prompt_ids))
        assert len(prompt_ids) + max_new <= window, "the request would run past the context window"
        if notes:
            log(f"fitted request into {window} tokens: {'; '.join(notes)}; "
                f"prompt {len(prompt_ids)} + reply up to {max_new}")
        base = {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "created": int(time.time()), "model": state["model_id"]}
        client_left = False
        # Invariant: no generation outlives answer(). A Reply starts generating as it is created, so
        # nothing may stand between that line and the try. The finally is the one place that stops it,
        # however answer() ends: a finished reply, an error, or a client gone even before the headers.
        reply = Reply(state["model"], tokenizer, prompt_ids, max_new, settings)
        try:
            if not settings["stream"]:
                message = {"role": "assistant", "content": "".join(reply)}
                return self.send_json(200, {**base, "object": "chat.completion", "usage": reply.usage(), "choices": [
                    {"index": 0, "message": message, "finish_reason": reply.finish_reason()}]})
            chunk = {**base, "object": "chat.completion.chunk"}

            def event(choices, **extra):
                self.wfile.write(b"data: " + json.dumps({**chunk, "choices": choices, **extra}).encode() + b"\n\n")
                self.wfile.flush()

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                event([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}])
                for text in reply:
                    event([{"index": 0, "delta": {"content": text}, "finish_reason": None}])
                event([{"index": 0, "delta": {}, "finish_reason": reply.finish_reason()}])
                if settings["include_usage"]:
                    event([], usage=reply.usage())
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:  # the client disconnected, perhaps while the headers were being sent
                client_left = True
            except Exception as err:  # the stream is open, so report the failure inside it
                traceback.print_exc()
                self.wfile.write(b"data: " + json.dumps(error_body(str(err), "server_error")).encode() + b"\n\n")
        finally:
            reply.stop()
            if client_left:
                log(f"client disconnected; stopped after {reply.completion_tokens} tokens")


# ---------------------------------------------------------------- start-up

def parse_args():
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Serve one Hugging Face chat model with an OpenAI-compatible API.")
    parser.add_argument("--model", required=True, help="Hugging Face repo id or local folder")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS,
                        help="reply length when a request does not set max_tokens")
    return parser.parse_args()


def main():
    """Start listening at once (so /health can report progress), then load the model and serve."""
    args = parse_args()
    device = pick_device(args.device)
    state = {"model_id": args.model, "max_new": args.max_new_tokens, "lock": threading.Lock(),
             "ready": False, "started": int(time.time())}
    Handler.state = state
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as err:
        raise SystemExit(f"error: cannot listen on {args.host}:{args.port}: {err}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"listening on http://{args.host}:{args.port}; loading {args.model} on {device} ...")
    started = time.time()
    try:
        state["model"], state["tokenizer"], state["window"], description = load_model(args.model, device)
    except Exception as err:
        server.shutdown()
        raise SystemExit(f"error: could not load {args.model}: {type(err).__name__}: {err}")
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    dtype = str(pick_dtype(device)).replace("torch.", "")
    log(f"ready: {args.model} ({description}); device {device}{gpu}; dtype {dtype}; "
        f"context window {state['window']} tokens; loaded in {time.time() - started:.1f} s")
    state["ready"] = True
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        log("shutting down")
        server.shutdown()


if __name__ == "__main__":
    main()
