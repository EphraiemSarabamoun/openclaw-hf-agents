"""Send one message to the local OpenClaw agent in a fresh session and return its reply.

This is the one door benchmark code uses to reach the agent, so every benchmark question goes
through OpenClaw exactly as a chat message does (never straight to the model server). It uses the
standard library only and imports nothing from this repository, because probatio loads it from
its own folder through probatio_ext.py.

It relies on the environment the launcher sets before any benchmark code runs:
  OCHF_OPENCLAW_BIN      the openclaw executable in the clone's node_modules
  OCHF_STATE_DIR         the launcher's state folder; OpenClaw runs with it as its working folder
  OPENCLAW_CONFIG_PATH   the config file the launcher wrote; read, never changed
  OCHF_JOBS              how many calls may run at once (missing means 1)

Several calls at once. OpenClaw lets only one `agent --local` use a state folder at a time, so
each call in flight takes a slot: slot k is <OCHF_STATE_DIR>/bench-slots/<k>/, with its own state
folder, cache folder and config file, and OpenClaw is pointed there. Up to OCHF_JOBS threads may
call ask() at once; more wait for a free slot. The slots are scratch: the first call in a process
empties bench-slots, so old sessions do not pile up.

Usage:
    import oneshot
    reply = oneshot.ask("Which is larger, 3 or 5?")
    reply = oneshot.ask("Who are you?", system="You are a careful assistant.")
"""
import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

PLUGIN_ID = "lean-prompt"            # the plugin whose config entry holds the system prompt
SESSION_PREFIX = "bench-"            # one-shot session ids read bench-<32 hex>, apart from chat sessions
SLOTS_FOLDER = "bench-slots"         # under OCHF_STATE_DIR: one folder per call that may run at once
JOBS_VARIABLE = "OCHF_JOBS"
DEFAULT_TIMEOUT = 600                # seconds; a CPU reply of 512 tokens from a small model fits easily
HEALTH_TIMEOUT = 3                   # seconds the model server gets to answer /health
HEALTH_EVERY = 5                     # seconds between /health checks while OpenClaw waits for a reply
STDERR_TAIL_CHARS = 600              # how much of OpenClaw's error output an AgentError quotes
KILL_GRACE_SECONDS = 5               # how long OpenClaw gets to exit after a terminate before it is killed
PRIVATE = 0o700                      # OpenClaw refuses state below a folder other users may write to
RUNNING_FILE = "openclaw.pid"        # in a slot while its OpenClaw runs: "<pid> <session id>", for stop_running()


class AgentError(RuntimeError):
    """A call that produced no reply: OpenClaw failed, timed out, could not start, or the model server is down."""


def ask(message: str, system: str | None = None, timeout: float = DEFAULT_TIMEOUT) -> str:
    """One message to the agent in a fresh OpenClaw session; returns the reply text.

    With `system`, that text is the agent's system prompt for this one call: the call's own copy
    of the config gets it as the lean-prompt plugin's `systemPrompt`; the launcher's config file is
    never changed. Safe to call from up to OCHF_JOBS threads at once.
    Raises AgentError on a failed call, a timeout, or a model server that does not answer.
    """
    if not isinstance(message, str):
        raise TypeError("message must be text")
    if system is not None and (not isinstance(system, str) or not system):
        # The plugin treats an empty prompt as missing and silently uses its default instead.
        raise ValueError("system must be non-empty text, or None for the configured prompt")
    source = Path(_setting("OPENCLAW_CONFIG_PATH"))
    original = source.read_bytes()
    config = json.loads(original)
    health = health_url(config)
    check_server(health)                       # a dead server fails here, in seconds
    with _POOL.slot() as folder:
        write_slot_config(folder / "openclaw.json", original, config, system)
        return _run(message, timeout, folder, health)


def jobs():
    """How many calls may run at once: OCHF_JOBS, or 1 when it is not set."""
    value = os.environ.get(JOBS_VARIABLE, "").strip()
    if not value:
        return 1
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"{JOBS_VARIABLE} must be a whole number of 1 or more, not {value!r}")
    return int(value)


def _setting(name):
    """One of the launcher's environment variables, or an AgentError naming the one that is missing."""
    value = os.environ.get(name)
    if not value:
        raise AgentError(f"{name} is not set; benchmarks must be started by the launcher")
    return value


# ---------------------------------------------------------------- the model server

def health_url(config):
    """The model server's /health address, from the provider of the agent's model in the launcher's config."""
    try:
        provider = config["agents"]["defaults"]["model"]["primary"].split("/", 1)[0]
        base = urllib.parse.urlsplit(config["models"]["providers"][provider]["baseUrl"])
    except (KeyError, TypeError, AttributeError):
        raise AgentError("the launcher's config names no model server; was it written by the launcher?") from None
    return f"{base.scheme}://{base.netloc}/health"


def server_down(url):
    """True only when the model server's port refuses the connection: nothing is listening there.

    Anything else counts as alive. A /health that times out means a busy server (a slow CPU can be
    slow to answer while it generates), and an HTTP error such as 503 means it answered; neither
    may fail a call that would have succeeded.
    """
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never route 127.0.0.1 via a proxy
    try:
        with no_proxy.open(url, timeout=HEALTH_TIMEOUT):
            return False
    except urllib.error.HTTPError:
        return False
    except urllib.error.URLError as err:
        return isinstance(err.reason, ConnectionRefusedError)
    except ConnectionRefusedError:
        return True
    except OSError:                              # a timeout or a reset while it reads: busy, not gone
        return False


def check_server(url):
    """Raise AgentError at once when the model server is down, instead of letting OpenClaw retry for minutes."""
    if server_down(url):
        raise AgentError(f"the model server is not answering: nothing is listening at {url}")


# ---------------------------------------------------------------- slots

class SlotPool:
    """Hands each call in flight its own slot folder; at most OCHF_JOBS are out at once."""

    def __init__(self):
        self.lock, self.free, self.root = threading.Lock(), None, None

    def start(self):
        """On first use in this process: empty the slots folder and make OCHF_JOBS slots available."""
        with self.lock:
            if self.free is not None:
                return
            size = jobs()
            root = Path(_setting("OCHF_STATE_DIR")) / SLOTS_FOLDER
            if root.is_symlink() or root.is_file():
                raise AgentError(f"{root} is not a folder")
            shutil.rmtree(root, ignore_errors=True)    # scratch sessions of an earlier run
            make_private(root)
            self.root, self.free = root, queue.Queue()
            for number in range(1, size + 1):
                self.free.put(number)

    @contextmanager
    def slot(self):
        """A free slot's folder, with private state and cache folders, held for the block."""
        self.start()
        number = self.free.get()
        try:
            folder = self.root / str(number)
            for part in (folder, folder / "state", folder / "cache"):
                make_private(part)
            yield folder
        finally:
            self.free.put(number)


def make_private(path):
    """Create a folder readable only by this user (OpenClaw checks this for its state)."""
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, PRIVATE)


def write_slot_config(path, original, config, system):
    """The slot's config for this call: the launcher's own bytes, or with `system` as the plugin's prompt."""
    if system is None:
        data = original
    else:
        try:
            entry = config["plugins"]["entries"][PLUGIN_ID]
        except (KeyError, TypeError):
            raise AgentError(f"the launcher's config has no {PLUGIN_ID} plugin entry") from None
        entry.setdefault("config", {})["systemPrompt"] = system
        data = (json.dumps(config, indent=2) + "\n").encode("utf-8")
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
        stream.write(data)


def slot_env(folder):
    """The environment for OpenClaw in a slot: its state, cache and config all inside the slot folder."""
    return {**os.environ, "OPENCLAW_STATE_DIR": str(folder / "state"), "XDG_CACHE_HOME": str(folder / "cache"),
            "OPENCLAW_CONFIG_PATH": str(folder / "openclaw.json")}


_POOL = SlotPool()


# ---------------------------------------------------------------- one OpenClaw run

def session_id():
    """A new session id, so every call starts from an empty conversation."""
    return SESSION_PREFIX + uuid.uuid4().hex


def command(message, session):
    """The OpenClaw command line for one message in a fresh local session.

    The message is passed as `--message=<text>`, one argument, so a message that begins with a dash
    can never be read as an option, and newlines and quotes reach OpenClaw untouched (no shell).
    """
    return [_setting("OCHF_OPENCLAW_BIN"), "agent", "--local", "--agent", "main",
            "--session-id", session, f"--message={message}"]


def _run(message, timeout, folder, health):
    """Run OpenClaw once in the slot `folder` and return its standard output, the reply, as text.

    While it runs, the model server is checked every HEALTH_EVERY seconds: if its port stops
    accepting connections, OpenClaw is stopped at once rather than left to retry for minutes.
    OpenClaw gets its own process group, so on a timeout, a dead server or a Ctrl-C everything it
    started is stopped too. While it runs, the slot's RUNNING_FILE names it, so stop_running() can
    end it should the process that called ask() be killed before it could clean up.
    """
    session = session_id()
    try:
        process = subprocess.Popen(command(message, session), cwd=_setting("OCHF_STATE_DIR"), env=slot_env(folder),
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
    except OSError as err:
        raise AgentError(f"could not start OpenClaw: {err}") from None
    running = folder / RUNNING_FILE
    deadline = time.monotonic() + timeout
    try:
        running.write_text(f"{process.pid} {session}\n", encoding="utf-8")
        while True:
            try:
                stdout, stderr = process.communicate(timeout=max(0.0, min(HEALTH_EVERY, deadline - time.monotonic())))
                break
            except subprocess.TimeoutExpired:   # still waiting: the output so far is kept for the next round
                if time.monotonic() >= deadline:
                    raise AgentError(f"no reply within {timeout:g} s") from None
                if server_down(health):
                    raise AgentError(f"the model server stopped during the call: nothing is listening at {health}") from None
    except BaseException:
        _stop(process.pid, process.wait)
        raise
    finally:
        running.unlink(missing_ok=True)
    if process.returncode != 0:
        detail = stderr.decode("utf-8", "replace").strip()[-STDERR_TAIL_CHARS:] or "no error output"
        raise AgentError(f"OpenClaw exited with status {process.returncode}: {detail}")
    return _reply_text(stdout)


def _reply_text(stdout):
    """The reply as OpenClaw printed it, minus the one newline its printing adds at the end."""
    text = stdout.decode("utf-8", "replace")
    return text[:-1] if text.endswith("\n") else text


def _stop(group, wait):
    """Terminate an OpenClaw process group, then kill it if it has not ended in time.

    `wait(seconds)` waits for the group's leader and raises subprocess.TimeoutExpired if it is
    still there: Popen.wait for a process this one started, _wait_gone for one found in a slot.
    """
    for stop_signal in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(group, stop_signal)
        except ProcessLookupError:
            return
        try:
            wait(KILL_GRACE_SECONDS)
            return
        except subprocess.TimeoutExpired:
            continue


def stop_running():
    """Stop every OpenClaw call still running in a slot, and return how many were stopped.

    For when the process that called ask() was killed before its own cleanup could run (the
    bridge does this after stopping probatio for good): those OpenClaw processes are in sessions
    of their own, so no signal to the caller reached them. Each slot's RUNNING_FILE names its
    process and session id; a process is stopped only when its command line still carries that
    session id, so a process id the system has since given to another program is left alone.
    """
    root = Path(_setting("OCHF_STATE_DIR")) / SLOTS_FOLDER
    stopped = 0
    for running in sorted(root.glob(f"*/{RUNNING_FILE}")):
        try:
            pid, session = running.read_text(encoding="utf-8").split()
            pid = int(pid)
        except (OSError, ValueError):
            continue
        if session in _command_line(pid):
            _stop(pid, lambda seconds, pid=pid: _wait_gone(pid, seconds))
            stopped += 1
        running.unlink(missing_ok=True)
    return stopped


def _command_line(pid):
    """The command line of a running process ('' when it is gone), from ps, which Linux and macOS both have."""
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else ""


def _wait_gone(pid, seconds):
    """Wait until process pid has ended, or raise subprocess.TimeoutExpired after `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    raise subprocess.TimeoutExpired("openclaw", seconds)
