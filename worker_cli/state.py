"""Run persistence under ~/.cache/worker, per-workspace flock, ps/watch/summary."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from .events import format_event, parse_text, summarize_events
from .models import TERMINAL_STATES, RunMeta, RunSummary


class LockHeldError(RuntimeError):
    pass


def state_root() -> Path:
    env = os.environ.get("WORKER_STATE_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "worker"


def runs_root() -> Path:
    return state_root() / "runs"


def locks_root() -> Path:
    return state_root() / "locks"


def run_dir(name: str) -> Path:
    return runs_root() / name


def ensure_run_dir(name: str) -> Path:
    d = run_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def meta_path_for(rd: Path) -> Path:
    return Path(rd) / "meta.json"


def save_meta(meta: RunMeta, rd: Path | None = None) -> Path:
    rd = Path(rd) if rd else ensure_run_dir(meta.name)
    p = meta_path_for(rd)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return rd


def load_meta(name: str) -> RunMeta | None:
    return load_meta_from_dir(run_dir(name))


def load_meta_from_dir(rd) -> RunMeta | None:
    p = meta_path_for(Path(rd))
    if not p.is_file():
        return None
    try:
        return RunMeta.from_dict(json.loads(p.read_text(encoding="utf-8")))
    except (ValueError, OSError):
        return None


def list_metas() -> list:
    root = runs_root()
    if not root.is_dir():
        return []
    metas = []
    for d in root.iterdir():
        if d.is_dir():
            m = load_meta_from_dir(d)
            if m:
                metas.append(m)
    metas.sort(key=lambda m: m.created_at, reverse=True)
    return metas


def read_done(rd) -> dict | None:
    p = Path(rd) / "done.json"
    if not p.is_file():
        return None
    try:
        v = json.loads(p.read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else None
    except (ValueError, OSError):
        return None


def write_done(rd, done: dict) -> Path:
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    p = rd / "done.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def effective_state(meta: RunMeta, done=None) -> str:
    if done is None:
        done = read_done(run_dir(meta.name))
    if done and done.get("state"):
        return str(done["state"])
    if pid_alive(meta.pid):
        return "running"
    if meta.state == "running" and meta.pid and not pid_alive(meta.pid):
        return "failed"
    if meta.state == "pending":
        return "running"
    return meta.state or "pending"


def lock_path_for_workspace(workspace) -> Path:
    key = hashlib.sha256(os.path.realpath(str(workspace)).encode()).hexdigest()
    return locks_root() / f"{key}.lock"


class WorkspaceLock:
    def __init__(self, fd, path, workspace, run_name):
        self.fd = fd
        self.path = Path(path)
        self.workspace = workspace
        self.run_name = run_name

    def release(self):
        if self.fd is None:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass
        self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.release()


def acquire_workspace_lock(workspace, run_name: str = "") -> WorkspaceLock:
    locks_root().mkdir(parents=True, exist_ok=True)
    path = lock_path_for_workspace(workspace)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        holder = ""
        try:
            holder = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
        os.close(fd)
        who = holder or "another worker"
        raise LockHeldError(
            f"workspace {workspace} is locked by {who} (lock: {path})") from None
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()} {run_name}\n".encode())
    except OSError:
        pass
    return WorkspaceLock(fd, path, workspace, run_name)


def round_files(rd, stem="run-", suffix=".jsonl"):
    rd = Path(rd)
    if not rd.is_dir():
        return []
    return sorted(rd.glob(f"{stem}*{suffix}"))


def collect_events(meta: RunMeta) -> list:
    rd = run_dir(meta.name)
    events = []
    for p in round_files(rd):
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        events.extend(parse_text(meta.harness, text))
    return events


def collect_events_for_round(meta: RunMeta, rnd: int) -> list:
    p = run_dir(meta.name) / f"run-{rnd:02d}.jsonl"
    if not p.is_file():
        return []
    try:
        return parse_text(meta.harness, p.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return []


def format_elapsed(seconds) -> str:
    try:
        s = int(round(float(seconds or 0)))
    except (TypeError, ValueError):
        s = 0
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def elapsed_for(meta: RunMeta, done=None) -> float:
    if done is None:
        done = read_done(run_dir(meta.name))
    if done and isinstance(done.get("elapsed"), (int, float)):
        return float(done["elapsed"])
    if meta.finished_at and meta.started_at:
        return max(0.0, meta.finished_at - meta.started_at)
    if meta.started_at:
        return max(0.0, time.time() - meta.started_at)
    return max(0.0, time.time() - (meta.created_at or time.time()))


def changed_files_for(workspace) -> list:
    try:
        r = subprocess.run(["git", "-C", str(workspace), "status", "--short"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if r.returncode != 0:
        return []
    out = []
    for line in r.stdout.splitlines():
        if len(line) > 3:
            out.append(line[3:].strip())
        elif line.strip():
            out.append(line.strip())
    return out


def build_summary(meta: RunMeta) -> RunSummary:
    rd = run_dir(meta.name)
    done = read_done(rd)
    events = collect_events(meta)
    agg = summarize_events(events)
    state = effective_state(meta, done)
    agent_rc = done.get("agent_rc") if done else meta.agent_rc
    verify_rc = done.get("verify_rc") if done else meta.verify_rc
    session_id = meta.session_id or agg.get("session_id")
    if done and done.get("session_id"):
        session_id = done["session_id"]
    return RunSummary(
        name=meta.name, harness=meta.harness, model=meta.model,
        effort=meta.effort, provider=meta.provider, workspace=meta.workspace,
        worktree=meta.worktree, session_id=session_id, state=state,
        elapsed=elapsed_for(meta, done), tool_calls=agg["tool_calls"],
        errors=agg["errors"], usage=agg.get("usage"), agent_rc=agent_rc,
        verify_rc=verify_rc, changed_files=changed_files_for(meta.workspace),
        final_text=agg.get("final_text") or "", pid=meta.pid, round=meta.round)


def ps_rows() -> list:
    rows = []
    for meta in list_metas():
        done = read_done(run_dir(meta.name))
        st = effective_state(meta, done)
        agg = summarize_events(collect_events(meta))
        el = elapsed_for(meta, done)
        rows.append({
            "name": meta.name, "harness": meta.harness,
            "model": meta.model or "-", "effort": meta.effort or "-",
            "provider": meta.provider, "state": st,
            "elapsed": format_elapsed(el), "elapsed_seconds": el,
            "tool_calls": agg["tool_calls"], "errors": agg["errors"],
            "worktree": meta.worktree or "-", "workspace": meta.workspace,
            "pid": meta.pid, "session_id": meta.session_id,
            "_sort": (meta.finished_at or meta.started_at or meta.created_at or 0),
            "_running": 0 if st == "running" else 1,
        })
    rows.sort(key=lambda r: (r["_running"], -r["_sort"]))
    for r in rows:
        r.pop("_sort", None)
        r.pop("_running", None)
    return rows


def format_summary(s: RunSummary) -> str:
    lines = [
        f"name: {s.name}",
        f"harness: {s.harness}",
        f"model: {s.model or '-'}",
        f"effort: {s.effort or '-'}",
        f"workspace: {s.workspace}",
    ]
    if s.worktree:
        lines.append(f"worktree: {s.worktree}")
    lines += [
        f"session_id: {s.session_id or '-'}",
        f"state: {s.state}",
        f"elapsed: {format_elapsed(s.elapsed)}",
        f"tool_calls: {s.tool_calls}",
        f"errors: {s.errors}",
    ]
    if s.usage:
        u = " ".join(f"{k}={v}" for k, v in sorted(s.usage.items())
                     if isinstance(v, (int, float)))
        lines.append(f"usage: {u}")
    lines.append(f"agent_rc: {s.agent_rc if s.agent_rc is not None else '-'}")
    lines.append(f"verify_rc: {s.verify_rc if s.verify_rc is not None else '-'}")
    if s.verify_rc is not None:
        lines.append("verify: PASS" if s.verify_rc == 0 else "verify: FAIL")
    if s.changed_files:
        lines.append("changed_files:")
        lines += [f"  {f}" for f in s.changed_files]
    if s.final_text:
        lines.append(f"final_message: {' '.join(s.final_text.split())[:300]}")
    return "\n".join(lines)


def format_watch_lines(meta: RunMeta, n=None) -> list:
    lines = []
    for e in collect_events(meta):
        line = format_event(e)
        if line:
            lines.append(line)
    if n is not None and n >= 0:
        lines = lines[-n:] if n else []
    return lines


__all__ = [n for n in dir() if not n.startswith("_")]