"""probatio adapter for the local OpenClaw agent: lets probatio ask this repository's agent its questions.

probatio (github.com/EphraiemSarabamoun/probatio) loads an optional file named probatio_ext.py
that sits beside its probatio.py, and calls its register(registry). probatio_bridge.py copies this
file there; it is never imported from this repository. The adapter registers one agent, id
`openclaw`, whose every call sends probatio's prompt unchanged to the OpenClaw agent the user
chats with (one fresh session per question, through oneshot.py) and hands the reply back
unchanged. probatio does all the planning and all the scoring.

What it declares, and why:
  - Class I only: these agents chat and cannot call tools, and Classes II and III are errands done
    with tools.
  - Memory off and both, never on: the agent loads no memory files at all (the launcher sets
    skipBootstrap and contextInjection "never"), so there is nothing for memory on to add.
    "both" is declared only because probatio v3 always asks every item twice, with and without
    memory, and refuses an agent that does not offer it; here the two passes ask the same agent.
  - Run families v3, v4, compare and cross (and rescore), but not versus or v3's demo, which
    always plan errands.
  - No efforts, no model choices, no config folder, no quota: the model is picked in the
    launcher's menu, and OpenClaw talks to a local server with nothing to meter.

Since this file runs from probatio's folder, it finds oneshot.py through OCHF_REPO_DIR, which the
bridge sets to this repository's folder. Like probatio's own adapters, register() only declares;
everything that runs or reads a file happens in the callbacks.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

from agent_registry import AgentSpec   # probatio's own module, beside this file once copied

AGENT_ID = "openclaw"
AGENT_LABEL = "OpenClaw agent (local model)"
REPO_VARIABLE = "OCHF_REPO_DIR"        # this repository's folder, set by probatio_bridge.py
MODEL_VARIABLE = "OCHF_MODEL_NAME"     # the model's display name, set by the launcher
PLUGIN_ID = "lean-prompt"              # the plugin whose config entry holds the system prompt
VERSION_TIMEOUT = 60                   # seconds for `openclaw --version`
NO_ESTIMATE = "no timing data: the time depends on the model and on this machine"

_oneshot_module = None
# probatio calls `call` from --jobs threads at once. Two threads loading oneshot.py at the same
# moment would make two slot pools sharing one slots folder, so the load happens under a lock.
_oneshot_lock = threading.Lock()


def oneshot():
    """This repository's oneshot.py, loaded once by path from the folder OCHF_REPO_DIR names."""
    global _oneshot_module
    with _oneshot_lock:
        if _oneshot_module is None:
            folder = os.environ.get(REPO_VARIABLE)
            if not folder:
                raise RuntimeError(f"{REPO_VARIABLE} is not set; run benchmarks through the launcher")
            path = Path(folder) / "oneshot.py"
            spec = importlib.util.spec_from_file_location("_openclaw_oneshot", path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load {path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _oneshot_module = module
        return _oneshot_module


def model_name():
    """The model the launcher serves, as its menu names it."""
    name = os.environ.get(MODEL_VARIABLE)
    if not name:
        raise RuntimeError(f"{MODEL_VARIABLE} is not set; run benchmarks through the launcher")
    return name


def call(prompt, condition, opts, server=None):
    """Ask one question: probatio's prompt goes to the agent unchanged and the reply comes back unchanged.

    `condition` (memory with or without) changes nothing here: the agent has no memory files to
    switch. A failed or timed-out call is returned as an error, which probatio records and retries.
    """
    if server is not None:
        raise RuntimeError("this agent is chat only and cannot run errands with tools")
    agent = oneshot()
    try:
        reply = agent.ask(prompt)
    except agent.AgentError as err:
        return None, str(err), None
    return reply, None, opts.model


def options(args):
    """The run's options. Refuses at once when the launcher's environment or an unsupported choice is missing."""
    model = model_name()
    if getattr(args, "model", None) not in (None, model):
        raise ValueError("the model is chosen in the launcher's menu; --model cannot change it")
    for variable in ("OCHF_OPENCLAW_BIN", "OCHF_STATE_DIR", "OPENCLAW_CONFIG_PATH", REPO_VARIABLE):
        if not os.environ.get(variable):
            raise RuntimeError(f"{variable} is not set; run benchmarks through the launcher")
    return SimpleNamespace(model=model, effort=None, workdir=str(Path(args.workdir).resolve()), config_dir=None,
                           config_source=args.config_source, features=[])


def memory_files(workdir, auto_memory, config_dir):
    """No memory files: the launcher's config turns OpenClaw's workspace files off."""
    return []


def config_dir():
    """No config folder for probatio to read: the agent's whole setup is the launcher's config file."""
    return None


def version():
    """The OpenClaw version. The model is not added: probatio prints and records it beside the version itself."""
    result = subprocess.run([os.environ["OCHF_OPENCLAW_BIN"], "--version"], capture_output=True, text=True,
                            timeout=VERSION_TIMEOUT, cwd=os.environ["OCHF_STATE_DIR"], stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        raise RuntimeError(f"openclaw --version exited with status {result.returncode}")
    return result.stdout.strip()


def setup_run(opts, out, family):
    """Nothing to prepare: every call starts its own OpenClaw session."""
    return None


def identity(args, opts):
    """What a resumed run must share with the first: the model and the agent's system prompt (by its sha256)."""
    config = json.loads(Path(os.environ["OPENCLAW_CONFIG_PATH"]).read_text(encoding="utf-8"))
    prompt = config["plugins"]["entries"][PLUGIN_ID]["config"]["systemPrompt"]
    return {"model": model_name(), "system_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()}


def rates_profile(model, effort):
    """No time estimate: probatio's profiles are measured on Claude Code and Codex."""
    return None, NO_ESTIMATE


def register(registry):
    """Declare the one OpenClaw agent through probatio's extension interface."""
    registry.register(AgentSpec(
        id=AGENT_ID, label=AGENT_LABEL, call=call, options=options, memory_files=memory_files,
        config_dir=config_dir, version=version, setup_run=setup_run, identity=identity, rates_profile=rates_profile,
        # No "versus" (and no "demo"): a versus run always plans errands, which this agent cannot run.
        families=("v3", "v4", "cross", "compare", "rescore"), classes=("I",), memory=("off", "both"),
        efforts=(), models=(), default_model_label="the model chosen in the launcher",
        time_note="No time estimate: it depends on the model and on this machine."))
