# openclaw-hf-agents

Chat in your terminal with the language models Ephraiem Sarabamoun has published on Hugging Face,
each running on your own machine as an [OpenClaw](https://github.com/openclaw/openclaw) agent.
One command installs what is needed, shows a menu of the models, downloads the one you pick and
opens the chat.

## Requirements

- Linux or macOS. On Windows, use WSL2.
- git.
- Node.js 24.16 or newer in the 24.x line, or 26.1 or newer (what OpenClaw 2026.12.2 requires).
  Get it from https://nodejs.org or with `nvm install 24`. Nothing is installed globally.
- [uv](https://docs.astral.sh/uv/) (recommended: it fetches the Python it needs), or Python 3.11 or
  newer. The `python3` that ships with macOS, and Ubuntu 22.04's, are too old; uv avoids that.
- Disk and memory, per model:

| model | download | runs on | memory used |
| --- | --- | --- | --- |
| an OLMo-2-1B model | 5.9 GB | NVIDIA GPU | about 3.1 GB of GPU memory |
| an OLMo-2-1B model | 5.9 GB | CPU | about 6 GB of RAM |
| commissar-steward-qwen3.5-4b-lora | 9.4 GB (adapter plus its Qwen3.5-4B base) | NVIDIA GPU | about 9.5 GB of GPU memory |
| commissar-steward-qwen3.5-4b-lora | 9.4 GB | CPU | about 27 GB of RAM (float32), slow |

On top of that, the first run installs Python packages into `.venv` (PyTorch with its CUDA
libraries is about 5 GB on Linux; much less on macOS) and OpenClaw into `node_modules` (about
0.7 GB). Model files go to the usual Hugging Face cache (`~/.cache/huggingface`).

## Quick start

```bash
git clone https://github.com/EphraiemSarabamoun/openclaw-hf-agents.git
cd openclaw-hf-agents
./run.sh
```

The first run takes a few minutes to install. npm prints warnings about install scripts it did not
run; they are expected and harmless. Later runs start at once. The menu looks like this:

```
Models by ephraiemsam16 on Hugging Face:
  1. commissar-steward-qwen3.5-4b-lora              LoRA adapter on Qwen/Qwen3.5-4B    9.4 GB
  2. OLMo-2-1B-corrigible                           full model                         5.9 GB
  3. OLMo-2-1B-corrigible-no-refusal-data           full model                         5.9 GB
  4. OLMo-2-1B-loyal-us-government                  full model                         5.9 GB
  5. OLMo-2-1B-loyal-us-government-no-refusal-data  full model                         5.9 GB
Pick a model [1-5], or q to quit:
```

Type a number. The model downloads (with progress bars), loads, and the chat opens. Type a
message and press Enter. `/reset` clears the conversation, `/new` starts a separate one for this
session, and `/exit` quits and stops the model.

## Options

```
./run.sh [model] [-m MESSAGE] [--device auto|cuda|mps|cpu] [--list]
```

- `model`: a menu number, a Hugging Face repo id such as `ephraiemsam16/OLMo-2-1B-corrigible`, or
  a folder on your disk that holds a model (used as it is, nothing is downloaded).
- `-m MESSAGE`: send one message, print the reply and exit, instead of opening the chat.
- `--device`: where the model runs. `auto` (the default) picks an NVIDIA GPU, then Apple's GPU
  (MPS), then the CPU.
- `--list`: print the menu and exit.
- The `HF_AUTHOR` environment variable lists another author's models instead.

No Hugging Face account or login is needed. The system prompt is in `system_prompt.txt`; edit
it to change how the agent is instructed. The OLMo models were trained with a short charter in
their system message that names the principal they serve; their model cards on
[Hugging Face](https://huggingface.co/ephraiemsam16) describe it, and you can put it in
`system_prompt.txt`.

## What to expect

- Chat only. Tools are switched off: the OLMo models cannot call them, and every model here is
  kept to plain conversation.
- The OLMo models have a context window of 4,096 tokens. In a long chat the oldest turns drop
  out of what the model sees, so it forgets the start of the conversation. The token counter at
  the bottom of the chat counts against 32,768, the size OpenClaw is told; the model server
  enforces the real limit (see Human.md).
- On an NVIDIA GPU, the adapter's first reply takes about half a minute while GPU code compiles
  once; later replies are quick. On the CPU, replies take several seconds (OLMo) to minutes.
- These are research models, not assistants for everyday use. Read their model cards on
  [Hugging Face](https://huggingface.co/ephraiemsam16) before you rely on anything they say.
- The first run of each model downloads several GB.
- Each model keeps its own conversation, and running `./run.sh` again with the same model
  continues it. `/reset` in the chat clears it.
- Only one chat runs at a time; a second `./run.sh` while one is open stops with a message.

Tested on Linux with an NVIDIA GPU and on Linux with the CPU only. Apple silicon should work
through MPS but has not been tested.

## Where things live

- The clone holds the code, `.venv` and `node_modules`.
- `~/.openclaw-hf-agents` holds everything OpenClaw writes: its config, conversations, cache and
  logs, plus `server.log` from the model server. Your own `~/.openclaw`, if you use OpenClaw
  elsewhere, is never read or changed.
- Downloaded models are in the Hugging Face cache, `~/.cache/huggingface/hub`.

To reset all conversations, delete `~/.openclaw-hf-agents`. To remove everything, delete the
clone, `~/.openclaw-hf-agents`, and the models you downloaded from `~/.cache/huggingface/hub`
(folders named `models--ephraiemsam16--...` and, for the adapter, `models--Qwen--Qwen3.5-4B`).

## How it works

1. `run.sh` checks Node.js, builds `.venv` and installs OpenClaw from the pinned lock file.
2. `launcher.py` lists the models from the Hugging Face API, downloads the one you pick and
   starts `server.py`.
3. `server.py` loads the model with transformers (and peft for an adapter) and serves it on
   `127.0.0.1` through an OpenAI-compatible API, fitting each request into the model's window.
4. The launcher writes an OpenClaw config pointing at that server, with tools off and a short
   system prompt supplied by the small plugin in `plugin/lean-prompt`.
5. OpenClaw's terminal chat runs until you exit; then the launcher stops the server.

[Human.md](Human.md) explains the code and the reasons behind its less obvious choices.

## Licence

MIT. See [LICENSE](LICENSE). The models have their own licences, stated on their model cards.
