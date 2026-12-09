"""Run persistence under ~/.cache/worker, per-workspace flock, ps/watch/summary."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from .events import format_event, parse_line, parse_text, read_events_file, summarize_events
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


def inbox_path_for(rd) -> Path:
    """WP2 inbox dir (see worker_cli.steer). Read paths never create it."""
    from .steer import inbox_dir

    return inbox_dir(rd)


def steers_path_for(rd) -> Path:
    """WP2 steers.jsonl lifecycle log path (see worker_cli.steer)."""
    from .steer import steers_log_path

    return steers_log_path(rd)


def steer_counts_for(rd) -> dict:
    from .steer import summarize_steers

    return summarize_steers(rd)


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
    files = sorted(rd.glob(f"{stem}*{suffix}"))
    if suffix == ".jsonl":
        # WP1: run-NN.events.jsonl is the normalized stream, not raw output.
        files = [p for p in files if not p.name.endswith(".events.jsonl")]
    return files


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


def events_path_for(rd, rnd) -> Path:
    return Path(rd) / f"run-{int(rnd):02d}.events.jsonl"


def _round_numbers(rd) -> list:
    rd = Path(rd)
    rounds = set()
    if not rd.is_dir():
        return []
    for p in list(rd.glob("run-*.events.jsonl")) + list(rd.glob("run-*.jsonl")):
        stem = p.name[len("run-"):]
        num = stem.split(".")[0]
        try:
            rounds.add(int(num))
        except ValueError:
            continue
    return sorted(rounds)


def _stamp_fallback(events, meta, rnd, seq_base=0):
    for i, e in enumerate(events):
        if e.round is None:
            e.round = rnd
        if not e.harness:
            e.harness = meta.harness
        if e.seq is None:
            e.seq = seq_base + i + 1
    return seq_base + len(events)


def collect_normalized_events(meta: RunMeta) -> list:
    """Prefer run-NN.events.jsonl per round; fall back to parsing raw."""
    rd = run_dir(meta.name)
    out = []
    for rnd in _round_numbers(rd):
        ep = events_path_for(rd, rnd)
        if ep.is_file():
            evs, _ = read_events_file(ep, 0)
            out.extend(evs)
            continue
        rp = rd / f"run-{rnd:02d}.jsonl"
        if rp.is_file():
            try:
                evs = parse_text(meta.harness,
                                 rp.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            _stamp_fallback(evs, meta, rnd)
            out.extend(evs)
    return out


def _tail_raw_file(path, harness, offset=0):
    """Complete-lines-only incremental parse of a raw run-NN.jsonl."""
    p = Path(path)
    if not p.is_file():
        return [], 0
    try:
        size = p.stat().st_size
    except OSError:
        return [], 0
    if offset is None or offset < 0 or offset > size:
        offset = 0
    try:
        with open(p, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], offset
    if not data:
        return [], offset
    complete = data.split(b"\n")[:-1]
    consumed = sum(len(line) + 1 for line in complete)
    events = []
    pos = offset
    for raw in complete:
        for e in parse_line(harness, raw.decode("utf-8", "replace")):
            if e.raw_offset is None:
                e.raw_offset = pos
            events.append(e)
        pos += len(raw) + 1
    return events, offset + consumed


def tail_events(meta: RunMeta, offsets=None):
    """Return (new_events, offsets) since the per-file byte offsets.

    offsets maps str(path) -> byte offset (plus str(path)+'#seq' counters
    for legacy raw fallback). Rotated/truncated files reset to 0 inside
    the readers. Legacy rounds without events.jsonl tail the raw file.
    """
    if offsets is None:
        offsets = {}
    rd = run_dir(meta.name)
    out = []
    for rnd in _round_numbers(rd):
        ep = events_path_for(rd, rnd)
        if ep.is_file():
            key = str(ep)
            evs, new_off = read_events_file(ep, offsets.get(key, 0))
            offsets[key] = new_off
            out.extend(evs)
            continue
        rp = rd / f"run-{rnd:02d}.jsonl"
        if rp.is_file():
            key = str(rp)
            evs, new_off = _tail_raw_file(rp, meta.harness, offsets.get(key, 0))
            offsets[key] = new_off
            seq_key = key + "#seq"
            _stamp_fallback(evs, meta, rnd, offsets.get(seq_key, 0))
            offsets[seq_key] = evs[-1].seq if evs else offsets.get(seq_key, 0)
            out.extend(evs)
    return out, offsets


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
    counts = steer_counts_for(rd)
    return RunSummary(
        name=meta.name, harness=meta.harness, model=meta.model,
        effort=meta.effort, provider=meta.provider, workspace=meta.workspace,
        worktree=meta.worktree, session_id=session_id, state=state,
        elapsed=elapsed_for(meta, done), tool_calls=agg["tool_calls"],
        errors=agg["errors"], usage=agg.get("usage"), agent_rc=agent_rc,
        verify_rc=verify_rc, changed_files=changed_files_for(meta.workspace),
        final_text=agg.get("final_text") or "", pid=meta.pid, round=meta.round,
        steers_delivered=counts["steers_delivered"],
        steers_pending=counts["steers_pending"],
        steer_note=str(done.get("steer_note") or "") if done else "")


def ps_rows() -> list:
    rows = []
    for meta in list_metas():
        done = read_done(run_dir(meta.name))
        st = effective_state(meta, done)
        agg = summarize_events(collect_events(meta))
        el = elapsed_for(meta, done)
        counts = steer_counts_for(run_dir(meta.name))
        capability = None
        try:
            from .harnesses import get_adapter

            if getattr(meta, "steer_transport", None) == "msp_stdio":
                capability = "mid_turn"  # WP5 run started in MSP mode
            else:
                capability = get_adapter(meta.harness).steer_capability
        except Exception:
            capability = None
        rows.append({
            "name": meta.name, "harness": meta.harness,
            "model": meta.model or "-", "effort": meta.effort or "-",
            "provider": meta.provider, "state": st,
            "elapsed": format_elapsed(el), "elapsed_seconds": el,
            "tool_calls": agg["tool_calls"], "errors": agg["errors"],
            "worktree": meta.worktree or "-", "workspace": meta.workspace,
            "pid": meta.pid, "session_id": meta.session_id,
            "pending_steers": counts["steers_pending"],
            "steers_delivered": counts["steers_delivered"],
            "steer_capability": capability,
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
    if s.steers_pending:
        lines.append(f"steers_pending: {s.steers_pending}")
    if s.steers_delivered:
        lines.append(f"steers_delivered: {s.steers_delivered}")
    if s.steer_note:
        lines.append(f"steer_note: {s.steer_note}")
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