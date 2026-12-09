"""Foreground & detached execution: spawn, timeout, verify, session capture."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import state
from .events import summarize_events
from .harnesses import get_adapter
from .models import TERMINAL_STATES


def prompt_path_for(rd, rnd: int) -> Path:
    return Path(rd) / f"prompt-{rnd:02d}.txt"


def log_path_for(rd, rnd: int) -> Path:
    return Path(rd) / f"run-{rnd:02d}.jsonl"


def stderr_path_for(rd, rnd: int) -> Path:
    return Path(rd) / f"run-{rnd:02d}.stderr"


def write_prompt_file(meta, prompt: str) -> Path:
    rd = state.ensure_run_dir(meta.name)
    p = prompt_path_for(rd, meta.round)
    p.write_text(prompt or "", encoding="utf-8")
    return p


def read_prompt_file(meta) -> str:
    p = prompt_path_for(state.run_dir(meta.name), meta.round)
    try:
        return p.read_text(encoding="utf-8")
    except OSError:
        return ""


def _kill_group(pid, sig):
    if not pid:
        return
    try:
        os.killpg(int(pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            os.kill(int(pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass


def build_for_meta(meta, prompt: str):
    adapter = get_adapter(meta.harness)
    rd = state.run_dir(meta.name)
    resume = meta.session_id if meta.round > 1 else None
    return adapter.build(
        prompt=prompt, model=meta.model, effort=meta.effort,
        readonly=meta.readonly, cwd=meta.workspace, run_dir=rd,
        resume_session_id=resume, provider=meta.provider,
        prompt_path=str(prompt_path_for(rd, meta.round)))


def write_verify_sh(meta) -> Path:
    rd = state.ensure_run_dir(meta.name)
    p = rd / "verify.sh"
    cmd = (meta.verify_cmd or "").rstrip()
    p.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + cmd + "\n",
                 encoding="utf-8")
    return p


def execute(meta, prompt=None, control=None, install_signals=False,
            detached=False) -> dict:
    """Run one round. Returns the done dict (also written to done.json)."""
    control = control if control is not None else {}
    rd = state.ensure_run_dir(meta.name)
    rnd = meta.round
    if prompt is None:
        prompt = read_prompt_file(meta)
    prompt_file = write_prompt_file(meta, prompt)
    started = time.time()
    meta.state = "running"
    meta.started_at = started
    meta.finished_at = None
    meta.agent_rc = None
    meta.verify_rc = None
    state.save_meta(meta, rd)
    # A stale done.json from a previous round must not end this round early.
    try:
        (rd / "done.json").unlink()
    except OSError:
        pass

    adapter = get_adapter(meta.harness)
    built = build_for_meta(meta, prompt)
    if built.session_id:
        meta.session_id = built.session_id
        state.save_meta(meta, rd)
    env = dict(os.environ)
    env.update(built.env or {})

    stdin_file = None
    out_f = open(log_path_for(rd, rnd), "wb")
    err_f = open(stderr_path_for(rd, rnd), "wb")
    old_handlers = {}
    proc = None
    try:
        if install_signals:
            def _handler(signum, frame):
                control["stopped"] = True
                _kill_group(control.get("agent_pid"), signal.SIGTERM)
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    old_handlers[sig] = signal.signal(sig, _handler)
                except (ValueError, OSError):
                    pass
        stdin_arg = subprocess.DEVNULL
        if built.prompt_via == "stdin":
            prefix = getattr(built, "prompt_prefix", None)
            if prefix:
                text = prefix + "\n\n" + (prompt or "")
                stdin_file = tempfile.TemporaryFile()
                stdin_file.write(text.encode("utf-8"))
                stdin_file.seek(0)
            else:
                stdin_file = open(prompt_file, "rb")
            stdin_arg = stdin_file
        timed_out = False
        kill_reason = None
        agent_rc = None
        try:
            proc = subprocess.Popen(
                built.argv, cwd=meta.workspace, env=env, stdin=stdin_arg,
                stdout=out_f, stderr=err_f, start_new_session=True)
        except OSError as e:
            err_f.write(f"worker: failed to exec {built.argv[0] if built.argv else ''}: {e}\n".encode())
            err_f.flush()
            agent_rc = 127
            proc = None
        if proc is not None:
            control["agent_pid"] = proc.pid
            meta.agent_pid = proc.pid
            if not detached:
                meta.pid = proc.pid
            state.save_meta(meta, rd)
            (rd / "agent.pid").write_text(str(proc.pid) + "\n", encoding="utf-8")

        kill_deadline = None
        deadline = started + float(meta.timeout) if meta.timeout else None
        while proc is not None and proc.poll() is None:
            now = time.time()
            if control.get("stopped") and kill_reason is None:
                kill_reason = "stopped"
                _kill_group(proc.pid, signal.SIGTERM)
                kill_deadline = now + 2.0
            if deadline and now >= deadline and not timed_out:
                timed_out = True
                kill_reason = "timeout"
                _kill_group(proc.pid, signal.SIGTERM)
                kill_deadline = now + 2.0
            if kill_deadline and now >= kill_deadline:
                _kill_group(proc.pid, signal.SIGKILL)
                kill_deadline = now + 2.0
            time.sleep(0.05)
        if proc is not None:
            agent_rc = proc.returncode
    finally:
        for sig, h in old_handlers.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass
        for f in (stdin_file, out_f, err_f):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
    try:
        (rd / "agent.pid").unlink()
    except OSError:
        pass
    control["agent_pid"] = None
    meta.agent_pid = None

    # Capture session_id from this round's events (muse is pre-generated).
    try:
        agg = summarize_events(state.collect_events_for_round(meta, rnd))
        if agg.get("session_id"):
            meta.session_id = agg["session_id"]
    except Exception:
        pass

    if timed_out:
        run_state = "timeout"
    elif kill_reason == "stopped" or control.get("stopped"):
        run_state = "stopped"
    elif agent_rc != 0:
        run_state = "failed"
    else:
        run_state = "ok"

    verify_rc = None
    if run_state == "ok" and meta.verify_cmd:
        vsh = write_verify_sh(meta)
        with open(rd / "verify.log", "ab") as vf:
            vr = subprocess.run(["bash", str(vsh)], cwd=meta.workspace,
                                stdout=vf, stderr=subprocess.STDOUT)
        verify_rc = vr.returncode
        run_state = "ok" if verify_rc == 0 else "verify-fail"

    finished = time.time()
    elapsed = max(0.0, finished - started)
    meta.state = run_state
    meta.finished_at = finished
    meta.agent_rc = agent_rc
    meta.verify_rc = verify_rc
    meta.pid = None
    meta.agent_pid = None
    state.save_meta(meta, rd)
    done = {
        "state": run_state, "agent_rc": agent_rc, "verify_rc": verify_rc,
        "session_id": meta.session_id, "elapsed": elapsed,
        "finished_at": finished, "round": rnd, "name": meta.name,
    }
    state.write_done(rd, done)
    return done


def spawn_detached(meta) -> int:
    """Spawn `python3 -m worker_cli._exec <run_dir>` in a new session."""
    rd = state.ensure_run_dir(meta.name)
    state.save_meta(meta, rd)
    repo_root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_root + (os.pathsep + existing if existing else "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "worker_cli._exec", str(rd)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
        cwd=meta.workspace or None, env=env)
    # Wait briefly (up to 2s) for the _exec runner to write its pid file.
    pid = proc.pid
    pid_file = rd / "pid"
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if pid_file.is_file():
            try:
                val = int(pid_file.read_text(encoding="utf-8").strip())
                if val:
                    pid = val
                    break
            except (ValueError, OSError):
                pass
        if proc.poll() is not None and not pid_file.exists():
            break
        time.sleep(0.02)
    return pid
