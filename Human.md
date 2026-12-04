# Human.md

A guide for a person reading this code for the first time.

## What it does

`./run.sh` lets anyone chat, in a terminal, with the models Ephraiem Sarabamoun has published on
Hugging Face. It lists the models, downloads the one picked, serves it on the local machine
through a small OpenAI-compatible server, and opens OpenClaw's terminal chat against that server.
Everything runs locally; the only network traffic is to the Hugging Face Hub (and to npm and PyPI
during the first install).

## Where execution starts

`run.sh` is the entry point. It checks Node.js, builds `.venv`, installs OpenClaw into
`node_modules`, and then replaces itself with `.venv/bin/python launcher.py`, passing every
argument through. `launcher.py` runs the rest of the flow and starts two child processes:
`server.py` (the model) and OpenClaw (the chat).

## Main flow

```mermaid
flowchart TD
    A[run.sh: check Node, build .venv, npm ci] --> B[launcher.py: list models on the Hub]
    B --> C[pick by number, repo id or folder]
    C --> D[download model and adapter base<br/>in a child process, with progress]
    D --> E[start server.py on a free port<br/>and wait for /health]
    E --> F[write openclaw.json and copy the plugin<br/>into ~/.openclaw-hf-agents]
    F --> G[openclaw chat, or one message with -m]
    G --> H[stop server.py]
```

## Important files

| file | job |
| --- | --- |
| `run.sh` | Bootstrap. Bash 3.2 compatible (macOS). Installs nothing until Node passes the version check. |
| `launcher.py` | Menu, download, server start and stop, OpenClaw config, chat. Linear, settings at the top. |
| `server.py` | Loads one model with transformers (and peft for an adapter) and serves `/health`, `/v1/models` and `/v1/chat/completions` on 127.0.0.1. Fits every request into the model's real context window. |
| `plugin/lean-prompt/` | A three-file OpenClaw plugin that replaces OpenClaw's long agent prompt with the text of `system_prompt.txt`. |
| `system_prompt.txt` | The system prompt the agent gets. Edit it freely. |
| `package.json`, `package-lock.json` | Pin OpenClaw to exactly 2026.12.2. |
| `requirements.txt` | Python packages for `server.py` and `launcher.py`. |

## Where to read next

Read `launcher.py` from `main()` downward; each step is one function. Then read `server.py`
from its module docstring: `load_model()` for how full models and adapters are loaded, and
`fit_prompt()` for how a long conversation is cut to fit. OpenClaw's own documentation is in
`node_modules/openclaw/docs/` after the first run.

## Decisions that are not obvious, and why

**Our own model server.** The models are published as transformers checkpoints (safetensors) and
one LoRA adapter. None has a GGUF file, so Ollama and llama.cpp cannot serve them, and vLLM needs
an NVIDIA GPU. A short server on transformers and the Python standard library runs every model
the same way on CUDA, Apple's MPS and the CPU.

**The lean-prompt plugin.** OpenClaw always sends its own agent prompt: about 7,600 characters
(roughly 1,600 tokens) of instructions about tools, messaging and updates, even with every tool
denied, skills off and workspace files off. That would fill about 40 percent of a 4,096-token
window with instructions the models cannot use. No config setting removes it; a plugin hook
(`before_prompt_build`) can replace it, which brings the system prompt down to the one line in
`system_prompt.txt`. Two details fail silently if missed: the plugin must use
`definePluginEntry`, and its config entry must set `hooks.allowConversationAccess: true`.

**OpenClaw is told the window is 32,768 tokens.** The OLMo models really have 4,096. When OpenClaw
is told 4,096, its own size estimate (well above the real token count) makes it summarize the
conversation with extra model calls after a few turns, shrink the reply budget, and sometimes
refuse a turn. Told 32,768, it sends one plain request per turn, and `server.py`, which knows the
real window and tokenizer, drops the oldest turns to fit. `maxTokens` is 512 so replies stay short
enough to leave room for the conversation.

**State lives in `~/.openclaw-hf-agents`, not in the clone.** OpenClaw refuses log and temporary
folders below any folder that other users may write to (it checks every parent folder up to `/`).
On Linux the default umask makes many clone locations group-writable, while a home folder is
not. So the launcher keeps OpenClaw's config, state, cache and the plugin copy in one private
folder (mode 700) in the home directory, sets `OPENCLAW_STATE_DIR`, `OPENCLAW_CONFIG_PATH` and
`XDG_CACHE_HOME` to point inside it, and runs OpenClaw from there. The user's own `~/.openclaw`
is never used. Without `XDG_CACHE_HOME`, OpenClaw would also create `~/.cache/openclaw`.

**`plugins.allow` lists only our plugin.** With its bundled plugins enabled, OpenClaw's terminal
chat contacts the Hugging Face router when `HF_TOKEN` is set and runs the user's `claude` command
to check its login. Allowing only our plugin stops both; a traced run shows OpenClaw connecting
to 127.0.0.1 and nothing else.

**OpenClaw's runtime-context messages are dropped in the server.** Every turn, OpenClaw adds a
second user message, "OpenClaw runtime context: ...", carrying the date and time zone. There is
no setting to turn it off, it costs about 48 tokens a turn, and it distracts a 1B model (it
answered "hello" with a speech about its identity). `server.py` removes exactly that block. The
short date stamp OpenClaw puts in front of each user message is harmless and stays.

**One chat session per model.** The chat is opened with `--session <name>-<hash>`: a readable form
of the model's name plus the first 16 hex characters of the SHA-1 of its repo id (or, for a local
folder, of its absolute path). Each model keeps its own conversation, switching models does not
carry one model's history into another, and the hash keeps apart two models whose names look
alike (or two folders with the same name).
`/reset` clears that conversation; `/new` opens a separate one that the next launch does not
return to.

**One launcher at a time.** OpenClaw allows a single local chat per state folder, and two launchers
would overwrite each other's config, so the launcher holds a lock file in the state folder and a
second one stops with a message.

**The download runs in a child process.** The download progress bars start helper threads that
keep drawing on the terminal, and one of them can crash with a traceback. Running the download in
a short-lived child process ends those threads before the chat opens.

**The server child gets its own session.** Ctrl-C in the chat belongs to OpenClaw. The server is
started in its own session so that the keystroke never reaches it directly, and the launcher
always stops it itself (terminate, wait, then kill) on a normal exit, an error, Ctrl-C or a closed
terminal.
