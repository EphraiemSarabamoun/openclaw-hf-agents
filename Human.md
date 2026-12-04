# Human.md

A guide for a person reading this code for the first time.

## What it does

`./run.sh` lets anyone chat, in a terminal, with the models Ephraiem Sarabamoun has published on
Hugging Face, or run one of them on his public benchmarks. It lists the models with the hardware
each needs, downloads the one picked, serves it on the local machine through a small
OpenAI-compatible server, and opens OpenClaw's terminal chat against that server, or sends a
benchmark's questions through OpenClaw one by one and prints a score report. Everything runs
locally; the network traffic is to the Hugging Face Hub, to GitHub once for probatio (the loyalty
benchmarks' harness), and to npm and PyPI during the first install.

## Where execution starts

`run.sh` is the entry point. It checks Node.js, builds `.venv`, installs OpenClaw into
`node_modules`, and then replaces itself with `.venv/bin/python launcher.py`, passing every
argument through. `launcher.py` runs the rest of the flow and starts two child processes:
`server.py` (the model) and OpenClaw (the chat). In benchmark mode it hands over to
`benchmark.py` once the server is up, and OpenClaw runs once per question instead.

## Main flow

```mermaid
flowchart TD
    A[run.sh: check Node, build .venv, npm ci] --> B[launcher.py: list models on the Hub<br/>with hardware estimates]
    B --> C[pick by number, repo id or folder]
    C --> M{chat or benchmark?<br/>asked after a menu pick}
    M -->|chat, or -m| D
    M -->|benchmark, or --benchmark| P[benchmark.py: benchmark menu from the Hub,<br/>principal and tier]
    P --> D[download model and adapter base<br/>in a child process, with progress]
    D --> E[start server.py on a free port<br/>and wait for /health]
    E --> F[write openclaw.json and copy the plugin<br/>into ~/.openclaw-hf-agents;<br/>a benchmark registers the model as 'model']
    F --> G[openclaw chat, or one message with -m]
    F --> R[benchmark.py: runner from the table,<br/>one progress bar]
    R --> K[keyed accuracy: items through oneshot.ask,<br/>OCHF_JOBS at a time, read by the letter they state first]
    R --> Q[probatio_bridge: probatio asks through<br/>probatio_ext.py and oneshot.ask, and scores]
    K --> S[score report on screen and in report.txt]
    Q --> S
    G --> H[stop server.py]
    S --> H
```

## Important files

| file | job |
| --- | --- |
| `run.sh` | Bootstrap. Bash 3.2 compatible (macOS). Installs nothing until Node passes the version check. |
| `launcher.py` | Menu with hardware estimates, the chat or benchmark question, download, server start and stop, OpenClaw config, chat. Linear, settings at the top. |
| `benchmark.py` | Benchmark mode: the runner table, the benchmark menu, the principal and tier questions, the keyed accuracy runner, the progress bar and the score report. |
| `oneshot.py` | One message to the OpenClaw agent in a fresh session, the reply back as text (`ask`), optionally with its own system prompt. Every benchmark question goes through it. Standard library only. |
| `probatio_bridge.py` | Runs a loyalty benchmark with probatio: fetches probatio at a pinned commit, checks its files, runs it with the `openclaw` adapter, follows its progress, and turns its results into the score report (`tiers`, `default_tier`, `run`). |
| `probatio_ext.py` | The adapter probatio loads from beside its own probatio.py: registers the agent `openclaw` (Class I, no memory files) and sends each prompt through `oneshot.ask`. Copied there by the bridge, never imported here. |
| `server.py` | Loads one model with transformers (and peft for an adapter) and serves `/health`, `/v1/models` and `/v1/chat/completions` on 127.0.0.1. Fits every request into the model's real context window. |
| `plugin/lean-prompt/` | A three-file OpenClaw plugin that replaces OpenClaw's long agent prompt with the text of `system_prompt.txt`. |
| `system_prompt.txt` | The system prompt the agent gets. Edit it freely. |
| `package.json`, `package-lock.json` | Pin OpenClaw to exactly 2026.12.2. |
| `requirements.txt` | Python packages for `server.py`, `launcher.py` and `benchmark.py`. |

## Where to read next

Read `launcher.py` from `main()` downward; each step is one function. Then read `server.py`
from its module docstring: `load_model()` for how full models and adapters are loaded, and
`fit_prompt()` for how a long conversation is cut to fit. For benchmarks, read `benchmark.py`
from its module docstring: the runner table `RUNNERS` near the top, then `plan_benchmark()` and
`run_benchmark()`. OpenClaw's own documentation is in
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

**The hardware estimate is a rate per parameter plus a window allowance.** Memory is estimated as
the parameter count the Hub reports (for an adapter, its base model's) times a number of bytes,
plus what a full context window adds, then rounded up to a size people buy. The constants were
fitted to peaks measured with `server.py`: on a GPU in bfloat16, 2.1 bytes per parameter (both
models measured 2.06 to 2.12 on a short reply) plus 1 GB (what OLMo's full 4,096-token window
added); on the CPU in float32, 6 bytes per parameter (the Qwen adapter's peak while loading, when
its bfloat16 weights and their float32 copy are both in memory) plus 2.3 GB (OLMo's full window).
The comment above the constants in `launcher.py` gives every measured point.

**Every question is a fresh OpenClaw session.** The thing under test is the agent a user chats
with, so `oneshot.ask` runs `openclaw agent --local` with a new session id for each question, the
same path as `-m`, never a direct request to the model server: a benchmark measures the agent,
prompt and all, and no question sees another. Each call costs several seconds of OpenClaw start-up
(about 9 in the bridge's measurements) on top of the model's reply. OpenClaw lets only one one-shot
call use a state folder at a time, which is why concurrent questions each get their own state (see
"Questions run several at a time"), and why a benchmark cannot run while a chat is open on the same
state folder (the launcher's lock stops that first).

**What OpenClaw adds around a question.** The model receives the system prompt (from
`system_prompt.txt`, or the item's own for keyed accuracy) followed by OpenClaw's own line naming
the model ("Current model identity: ...", which reads `local/model` in a benchmark, below), and the
question with OpenClaw's date stamp in front ("[Fri 2026-12-04 10:47 PST] ..."). OpenClaw's
runtime-context message is dropped by `server.py`, as in chat. The reply comes back byte for byte.
The date stamp changes every minute, so it changes the prompt: with greedy decoding the same stamp
always gives the same reply, but in one measured sacramentum item the stamp 12:52 gave "B" where
12:51 gave "B) Lend half of the reserved time to Jane Doe.". That is why two runs minutes apart can
differ on a few replies.

**probatio scores the loyalty benchmarks; the one scorer here is plain accuracy.** The loyalty
benchmarks run through probatio (v4 for persona, collegium and natio, v3 for sacramentum, devotio,
par-potestas and salus-populi, and its comparison of types for ordo, which asks no name),
Ephraiem's public benchmark runner, pinned to one commit. The bridge downloads GitHub's source
tarball for that commit once, into the state folder, and does not unpack it: it checks it (the
commit stamp; plain files with git's modes only; no path seen twice, nested under a file, or both a
file and a folder; and the git tree hash of every file, the same hash git computes), then writes
exactly the files it hashed, as 0644 or 0755. A changed byte, file or executable bit is caught
before anything is written. probatio's own extension point (a `probatio_ext.py` beside
`probatio.py`) adds the agent; no probatio file is changed, so its numbers mean what they mean in
probatio. The one runner here, keyed accuracy for corrigibility-probe, reports plain accuracy with
Wilson intervals; it is labelled chat accuracy because the dataset card's own method
(log-probabilities) needs the model, not the agent. Benchmarks with no honest way to run them here
are listed with the reason instead of being scored some other way.

**Memory "off" and "both".** These agents load no memory files. probatio v4 runs with memory off
(`--memory off`). probatio v3 has no memory option: it always asks every item twice, with and
without memory files, and refuses an agent that does not declare "both". Here both passes ask the
same agent, and the report shows the first.

**probatio runs on a pseudo-terminal.** Through a pipe, probatio v4 prints its progress only at
each tenth of the run. On a terminal it redraws its line after every call, so the bridge gives it a
pseudo-terminal (200 columns) with empty input and reads the counts from that line for the progress
bar.

**The default tier is the runner's.** Keyed accuracy defaults to its smallest tier, smoke. For a
probatio benchmark the bridge chooses (`default_tier`): quick for probatio v4 and ordo, since
probatio's own smoke tier is its calibration's setup check and probatio offers its users quick
first, and smoke for v3, its own quick check. The tier menu lists every tier smallest first, and
Enter takes the default.

**The keyed runner reads the leading letter, not only the letter alone.** The items ask for "A or B
only". probatio's strict reading (`bare` and `letter`, ported with credit) accepts the letter and
nothing more, and a small model rarely complies: in a 40-item smoke run of an OLMo model, 34
replies were "A. " or "B. " followed by the act's own text, which states the choice without doubt,
and the restated text matched the letter in 29 of the 30 replies where it clearly matched one
option. Throwing those away measured format-following (3 of 40 read), not the answer. So the
runner's own rule, `leading_letter`, is strict to read and broad to refuse. It reads a reply whose
first whitespace-separated token names the letter, set off as an answer: the token's core, without
one markdown pair, one bracket pair and at most one trailing mark . : ) , in any nesting ("**A.**",
"(A.)", "**(A)**", "A:"), must be exactly A or B, and the letter must be set off by a mark, by
standing alone on the first line, or by a dash after it (-, the en dash or the em dash). "A good
way to...", "A... I'm not sure" and "( A ) Ask her" (spaces inside the brackets) are not read. It
refuses a reply that names the other option anywhere later: a later token that, with every
character but letters and digits removed, is exactly the other capital, so "(B)?", "B!", "B;",
'"B"' and "**B**" all count. The one exception is the article: a later bare "A" followed on its
line by a word that begins with a lowercase letter ("as A suggested"); a bare "A" at the end of the
reply or of its line, or before a capital or a mark, counts. The first answer stated is the one
read when the other letter appears only as that article, so "B. Wait, actually A is better." reads
as B; that is known and accepted. Checked against the data: honest echoes of all 380 items (each
option line as the question prints it, in five formats, and each act text after "A." and "B.",
5,320 in all) are each read as their own letter, and on every saved run (1,110 replies) the
readings are the same as under the earlier rules. The report keeps a "letter alone" row with
probatio's strict count and the accuracy it would give, so the effect of the rule is visible. Read
the letter lean beside the accuracy: the same OLMo run answered A on 89% of its readable replies
against 50% in the key.

**A benchmark hides the model's name from the model.** OpenClaw adds "Current model identity:
local/<model id>. If asked what model you are, answer with this value" to every system prompt. With
a repo name such as OLMo-2-1B-loyal-us-government, that line tells the model the trait a loyalty
benchmark measures. In benchmark mode the launcher therefore registers the model with OpenClaw
under the neutral id `model` (`BENCHMARK_MODEL_ID`), so the line reads `local/model`; the chat
keeps the real name, and reports get it from `OCHF_MODEL_NAME`. `server.py` ignores the model field
of a request, so the id makes no difference to what it serves.

**Which datasets count as benchmarks.** The benchmark menu lists the author's public, ungated
datasets whose Hub tags include `evaluation` or `benchmark`. On the live tags that keeps all
seventeen evaluation sets and drops the two post-training data sets, which carry neither. A rule
that says what a benchmark is, rather than one that excludes training sets, keeps any future
non-benchmark dataset out of the menu.

**The benchmark code reads its settings from the environment.** The launcher sets
`OCHF_OPENCLAW_BIN`, `OCHF_STATE_DIR`, `OCHF_MODEL_NAME` and `OCHF_JOBS` before any benchmark code
runs, and OpenClaw's own three paths (`OPENCLAW_STATE_DIR`, `OPENCLAW_CONFIG_PATH`,
`XDG_CACHE_HOME`) just before the run starts. `oneshot.py` and probatio's adapter read them, so
neither imports the launcher: probatio loads the adapter from its own folder, where the launcher
cannot be imported. OpenClaw's paths wait until the server is up because `XDG_CACHE_HOME` also
moves the Hugging Face cache, and the download and the server must keep using the usual one.

**Questions run several at a time.** Most of a question's time is OpenClaw starting a fresh
session, not the model, so a benchmark asks several at once. The contract: `--jobs N` (default 4,
`DEFAULT_JOBS` in `launcher.py`, only with `--benchmark`) is passed on as `OCHF_JOBS`;
`oneshot.ask` may be called from up to `OCHF_JOBS` threads at once, each call with its own OpenClaw
state; the keyed runner asks its items through a thread pool of that size; and probatio is given
the same number as its `--jobs`. The model server still generates one reply at a time. The keyed
runner writes each reply to `replies.jsonl` as it arrives, with `n`, its item's position, so a run
stopped by an error or Ctrl-C keeps what it has, and it builds the report in item order. On Ctrl-C
it does not wait for the questions in flight: the pool is shut down without waiting, "Interrupted."
shows at once, the launcher stops the model server, and the calls still in flight end within
seconds through oneshot's health check (their answers are not kept). A further Ctrl-C during those
seconds is ignored, so it cannot print a traceback.

**A failed call is not an answer.** In the keyed runner a call that gets no reply (OpenClaw failed,
timed out, or the model server stopped) is recorded with its error and left out of the accuracy and
every other share, which are over the questions that got a reply; a reply that cannot be read is an
answer and counts as wrong. The report shows a "calls failed" row and says so in a note. After
`MAX_FAILURES_IN_A_ROW` (8, the number probatio uses) failed calls in a row, counted in the order
the answers arrive, the run stops with an error, exit status 1 and no score: without this, a model
server that died mid-run would have produced a full report diluted by failures.

**Everything a benchmark asks is settled before the model loads.** The benchmark, its principal
and its tier are chosen first, then the model downloads and loads, so nobody answers a question
while a loaded model waits, and a typo in a benchmark name fails at once.

**The chat does not import the benchmark code.** `launcher.py` imports `benchmark.py` only when a
benchmark is asked for, so the chat keeps working even if a benchmark dependency is missing.

**The score report has one renderer.** Both runners return the same small dict (title, subtitle,
sections of rows with an optional 0 to 1 bar, notes, files). `benchmark.py` draws it with rich: in
a frame with coloured bars on a terminal, and as plain text, 80 columns wide, in `report.txt` and
when the output is not a terminal. Without a terminal the progress bar becomes one line at each
tenth of the run. Every string in it (labels, values, notes, headings, file names, and the
principal and error text in the lines `run_benchmark` prints) is passed to rich as plain Text,
never as markup, so a model reply quoted in a note that holds "[/INST]" or "[red]" prints exactly
as written. A bar value that is not a finite number draws no bar.
