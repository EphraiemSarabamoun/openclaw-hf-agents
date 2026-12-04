#!/usr/bin/env python3
"""Pick a Hugging Face model and chat with it as a local OpenClaw agent.

Started by run.sh, which prepares .venv and node_modules first. The flow is linear:
  1. list the author's public chat models on the Hugging Face Hub and let the user pick one;
  2. download it (and an adapter's base model) with visible progress;
  3. start server.py, which serves the model through an OpenAI-compatible API on 127.0.0.1;
  4. write an OpenClaw config that points at that server and uses a short system prompt;
  5. run OpenClaw's terminal chat (or one message with -m), then stop the server.

OpenClaw's state and config live in STATE_DIR, never in the user's own ~/.openclaw.

Usage: launcher.py [model] [-m MESSAGE] [--device auto|cuda|mps|cpu] [--list]
"""
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError

# ---------------------------------------------------------------- settings, each named once

AUTHOR = os.environ.get("HF_AUTHOR") or "ephraiemsam16"   # whose models the menu lists
MENU_PIPELINE = "text-generation"
MENU_LIBRARIES = ("transformers", "peft")
WEIGHT_SUFFIXES = (".safetensors", ".bin")                 # files counted as download size

# One fixed folder in the home directory holds everything OpenClaw writes. It is not inside the
# clone because OpenClaw refuses log and temp folders below any folder that other users may
# write to, which is common for clone locations on Linux (umask 002) and rare for a home folder.
STATE_DIR = Path.home() / ".openclaw-hf-agents"
CONFIG_PATH = STATE_DIR / "openclaw.json"
SERVER_LOG = STATE_DIR / "server.log"
LOCK_PATH = STATE_DIR / "launcher.lock"

REPO_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = REPO_DIR / "server.py"
PLUGIN_SOURCE = REPO_DIR / "plugin" / "lean-prompt"
SYSTEM_PROMPT_FILE = REPO_DIR / "system_prompt.txt"
OPENCLAW_BIN = REPO_DIR / "node_modules" / ".bin" / "openclaw"

PLUGIN_ID = "lean-prompt"
PROVIDER_ID = "local"
# OpenClaw is told the window is 32768 tokens although the OLMo models have 4096. Told the real
# size, OpenClaw's own (generous) size estimate makes it compact or refuse turns early. With the
# larger number it sends the whole conversation, and server.py fits it into the real window.
DECLARED_CONTEXT_WINDOW = 32768
REPLY_TOKENS = 512                     # longest reply OpenClaw asks for

HEALTH_POLL_SECONDS = 0.5
LOAD_TIMEOUT_SECONDS = 30 * 60         # CPU loading of a large model can take minutes
STOP_GRACE_SECONDS = 10                # how long the server gets to exit before it is killed
LOG_TAIL_LINES = 20                    # server.log lines shown when the server fails
SESSION_HASH_CHARS = 16                # hex characters of SHA-1 that keep chat session names distinct


def die(message):
    """Print an error for the user and exit with status 1."""
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def parse_args():
    """Read the command line."""
    parser = argparse.ArgumentParser(
        prog="run.sh", description=f"Chat with a Hugging Face model by {AUTHOR} as a local OpenClaw agent.")
    parser.add_argument("model", nargs="?",
                        help="menu number, Hugging Face repo id, or local model folder (default: show the menu)")
    parser.add_argument("-m", "--message", help="send one message, print the reply and exit")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], help="where the model runs (default: auto)")
    parser.add_argument("--list", action="store_true", help="print the menu and exit")
    return parser.parse_args()


# ---------------------------------------------------------------- 1. the menu

def weights_gb(api, repo_id):
    """Total size in GB of the weight files in a Hub repo."""
    info = api.model_info(repo_id, files_metadata=True)
    return sum(f.size or 0 for f in info.siblings if f.rfilename.endswith(WEIGHT_SUFFIXES)) / 1e9


def adapter_base(model):
    """The base model id an adapter declares in its Hub tags, or None for a full model."""
    for tag in model.tags or []:
        if tag.startswith("base_model:adapter:"):
            return tag.split(":", 2)[2]
    return None


def list_menu_models(author):
    """Return (rows, skipped): the author's public, ungated chat models, and how many others exist."""
    api = HfApi()
    rows, skipped = [], 0
    for model in api.list_models(author=author, full=True):
        usable = (not model.private and not model.gated and model.pipeline_tag == MENU_PIPELINE
                  and model.library_name in MENU_LIBRARIES)
        if not usable:
            skipped += 1
            continue
        base = adapter_base(model) if model.library_name == "peft" else None
        size = weights_gb(api, model.id) + (weights_gb(api, base) if base else 0.0)
        kind = f"LoRA adapter on {base}" if base else "full model"
        rows.append({"id": model.id, "name": model.id.split("/", 1)[1], "kind": kind, "size_gb": size})
    rows.sort(key=lambda row: row["name"].lower())
    return rows, skipped


def print_menu(rows, skipped):
    """Show the numbered menu."""
    print(f"Models by {AUTHOR} on Hugging Face:")
    name_width = max(len(row["name"]) for row in rows)
    kind_width = max(len(row["kind"]) for row in rows)
    for number, row in enumerate(rows, 1):
        print(f"  {number}. {row['name']:<{name_width}}  {row['kind']:<{kind_width}}  {row['size_gb']:5.1f} GB")
    if skipped:
        print(f"  ({skipped} other public model(s) skipped: not text-generation chat models, gated, or not transformers/peft)")


def load_menu():
    """List the models, or explain why the Hub could not be reached."""
    try:
        rows, skipped = list_menu_models(AUTHOR)
    except Exception as err:  # network down, Hub error: the user can still pass a local folder
        die(f"could not list models from the Hugging Face Hub ({type(err).__name__}: {err}). "
            "You can still pass a local model folder: ./run.sh /path/to/model")
    if not rows:
        die(f"no public text-generation models by {AUTHOR} were found on the Hugging Face Hub")
    return rows, skipped


# ---------------------------------------------------------------- 2. picking and downloading

def resolve_choice(choice, rows):
    """Turn a menu number, repo id or folder into (model for server.py, short name, is_local)."""
    folder = Path(choice).expanduser()
    if folder.is_dir():
        return str(folder.resolve()), folder.resolve().name, True
    if choice.isdigit():
        if rows is None:
            rows, _ = load_menu()
        if not 1 <= int(choice) <= len(rows):
            die(f"there is no model number {choice}; pick 1 to {len(rows)}")
        return rows[int(choice) - 1]["id"], rows[int(choice) - 1]["id"], False
    if re.fullmatch(r"[\w.-]+/[\w.-]+", choice):
        return choice, choice, False
    die(f"'{choice}' is not a menu number, a Hugging Face repo id (owner/name) or an existing folder")


def ask_for_choice(rows):
    """Prompt until the user types a menu number; 'q' quits."""
    if not sys.stdin.isatty():
        die("no model given and no terminal to ask in; pass a menu number, repo id or folder")
    while True:
        try:
            answer = input(f"Pick a model [1-{len(rows)}], or q to quit: ").strip()
        except EOFError:  # Ctrl-D: treat as quitting
            print()
            sys.exit(0)
        if answer.lower() in ("q", "quit", "exit"):
            sys.exit(0)
        if answer.isdigit() and 1 <= int(answer) <= len(rows):
            return answer


def fetch(repo_id):
    """Child process body: download a Hub model, and an adapter's base model, with progress bars."""
    try:
        print(f"Downloading {repo_id} (files already downloaded are reused) ...", flush=True)
        folder = Path(snapshot_download(repo_id))
        adapter_config = folder / "adapter_config.json"
        if adapter_config.is_file():
            base = json.loads(adapter_config.read_text())["base_model_name_or_path"]
            print(f"\nDownloading its base model {base} ...", flush=True)
            snapshot_download(base)
        print(flush=True)
    except RepositoryNotFoundError:
        die(f"{repo_id} was not found on the Hugging Face Hub (or it is private)")
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as err:  # network or disk trouble: report it plainly
        die(f"could not download {repo_id} ({type(err).__name__}: {err})")


def download(repo_id):
    """Download the model before the server starts, so progress bars never land inside the chat.

    It runs in a short-lived child process because the progress bars start helper threads that
    keep drawing on the terminal (and tqdm's monitor thread can crash noisily). When the child
    exits, they are gone, and the chat screen stays clean.
    """
    child = multiprocessing.get_context("spawn").Process(target=fetch, args=(repo_id,))
    child.start()
    child.join()
    if child.exitcode:
        sys.exit(130 if child.exitcode in (130, -signal.SIGINT) else 1)


# ---------------------------------------------------------------- 3. the model server

def make_private(path):
    """Create a folder readable only by this user; OpenClaw insists on that for its state."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def hold_single_instance_lock():
    """Stop with a clear message when another launcher already uses STATE_DIR.

    OpenClaw allows one chat per state folder, and two launchers would overwrite each other's
    config. The lock is released automatically when this process exits.
    """
    handle = open(LOCK_PATH, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        die(f"another chat started by this launcher is still running (state folder {STATE_DIR}). "
            "Close it first, then try again.")
    return handle


def free_port():
    """Ask the operating system for a free TCP port on 127.0.0.1."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def start_server(model, port, device):
    """Start server.py as a child process writing to SERVER_LOG.

    The child gets its own session so that Ctrl-C in the chat does not reach it directly;
    this launcher always stops it itself (see stop_server).
    """
    command = [sys.executable, str(SERVER_SCRIPT), "--model", model, "--port", str(port)]
    if device:
        command += ["--device", device]
    with open(SERVER_LOG, "w") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def server_ready(port):
    """True when /health answers 200; False while the server is starting or loading."""
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never route 127.0.0.1 via a proxy
    try:
        with no_proxy.open(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def wait_until_ready(server, port, name):
    """Poll /health until the model is loaded; stop with the log's tail if the server dies."""
    print(f"Loading {name} (this can take a minute; log: {SERVER_LOG}) ...", flush=True)
    started = time.time()
    while not server_ready(port):
        if server.poll() is not None:
            tail = SERVER_LOG.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:]
            print("\n".join(tail), file=sys.stderr)
            die(f"the model server stopped while loading {name} (full log: {SERVER_LOG})")
        if time.time() - started > LOAD_TIMEOUT_SECONDS:
            die(f"the model server did not become ready within {LOAD_TIMEOUT_SECONDS // 60} minutes")
        time.sleep(HEALTH_POLL_SECONDS)
    print(f"Model ready after {time.time() - started:.0f} s.", flush=True)


def stop_server(server):
    """Stop the server child: terminate, wait, and kill it if it does not exit in time."""
    if server is None or server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


# ---------------------------------------------------------------- 4. the OpenClaw config

def install_plugin():
    """Copy the lean-prompt plugin into STATE_DIR, so OpenClaw loads it from a private path."""
    target = STATE_DIR / "plugin" / PLUGIN_ID
    make_private(target.parent)
    shutil.copytree(PLUGIN_SOURCE, target, dirs_exist_ok=True)
    os.chmod(target, 0o700)
    return target


def write_config(model_id, port, plugin_dir):
    """Write openclaw.json: one local provider, one model, no tools, and the short system prompt."""
    config = {
        "agents": {"defaults": {
            "model": {"primary": f"{PROVIDER_ID}/{model_id}"},
            "skipBootstrap": True,          # do not create AGENTS.md, SOUL.md and the like
            "contextInjection": "never",    # and never inject workspace files into the prompt
            "skills": [],
            "thinkingDefault": "off",
        }},
        "tools": {"deny": ["*"], "toolSearch": False},   # chat only: these models cannot call tools
        "update": {"checkOnStart": False},
        "logging": {"consoleLevel": "error"},
        # Only our plugin may load. This also keeps OpenClaw's bundled provider plugins from
        # probing other services (for example the Hugging Face router when HF_TOKEN is set).
        "plugins": {
            "allow": [PLUGIN_ID],
            "load": {"paths": [str(plugin_dir)]},
            "entries": {PLUGIN_ID: {
                "enabled": True,
                "hooks": {"allowConversationAccess": True},   # without it the hook is skipped
                "config": {"systemPrompt": SYSTEM_PROMPT_FILE.read_text().strip()},
            }},
        },
        "models": {"providers": {PROVIDER_ID: {
            "baseUrl": f"http://127.0.0.1:{port}/v1",
            "apiKey": "local",
            "api": "openai-completions",
            "models": [{
                "id": model_id,
                "name": model_id.split("/")[-1],
                "input": ["text"],
                "reasoning": False,
                "contextWindow": DECLARED_CONTEXT_WINDOW,
                "maxTokens": REPLY_TOKENS,
            }],
        }}},
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")


# ---------------------------------------------------------------- 5. the chat

def openclaw_env():
    """Environment for OpenClaw: all of its state, config and cache inside STATE_DIR."""
    return {**os.environ,
            "OPENCLAW_STATE_DIR": str(STATE_DIR / "state"),
            "OPENCLAW_CONFIG_PATH": str(CONFIG_PATH),
            "XDG_CACHE_HOME": str(STATE_DIR / "cache")}


def run_openclaw(arguments):
    """Run OpenClaw in the foreground from STATE_DIR and return its exit status.

    While it runs, Ctrl-C belongs to OpenClaw, so this process ignores it and cleans up after.
    """
    previous = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        return subprocess.call([str(OPENCLAW_BIN), *arguments], cwd=STATE_DIR, env=openclaw_env())
    finally:
        signal.signal(signal.SIGINT, previous)


def session_name(reference):
    """A stable chat session name per model, so each model keeps its own conversation.

    `reference` is the model's canonical reference: the repo id of a Hub model, or the resolved
    absolute path of a local folder. The name is a readable slug of its last part plus a short
    hash of the whole reference. The slug alone is not enough: "alice/chat-1b" and "bob/chat-1b"
    give the same slug, and so do two folders with the same name in different places.
    """
    last_part = reference.rstrip("/").split("/")[-1]
    readable = re.sub(r"[^a-z0-9]+", "-", last_part.lower()).strip("-") or "model"
    digest = hashlib.sha1(reference.encode("utf-8")).hexdigest()[:SESSION_HASH_CHARS]
    return f"{readable}-{digest}"


def main():
    """Run the whole flow and always stop the server child on the way out."""
    args = parse_args()
    for stop_signal in (signal.SIGTERM, signal.SIGHUP):   # turn these into a normal exit, so cleanup runs
        signal.signal(stop_signal, lambda number, _frame: sys.exit(128 + number))

    rows = None
    if args.list or args.model is None:
        rows, skipped = load_menu()
        print_menu(rows, skipped)
        if args.list:
            return 0
    model, name, is_local = resolve_choice(args.model or ask_for_choice(rows), rows)

    make_private(STATE_DIR)
    lock = hold_single_instance_lock()   # kept open for the life of this process
    if not is_local:
        download(model)
    for folder in ("state", "cache"):
        make_private(STATE_DIR / folder)
    plugin_dir = install_plugin()

    server = None
    try:
        port = free_port()
        server = start_server(model, port, args.device)
        wait_until_ready(server, port, name)
        write_config(name, port, plugin_dir)
        if args.message:
            once = ["agent", "--local", "--agent", "main", "--session-id", f"once-{uuid.uuid4().hex[:12]}",
                    "--message", args.message]
            return run_openclaw(once)
        print("Starting the chat. Type /reset to clear the conversation and /exit to quit.", flush=True)
        return run_openclaw(["chat", "--session", session_name(model)])
    finally:
        stop_server(server)
        lock.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
