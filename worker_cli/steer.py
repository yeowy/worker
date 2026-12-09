"""Lock-free per-run steer inbox (steering spec C.1/C.3, WP2).

Messages live under ``runs/<name>/inbox/`` and are appended under the
short-lived ``inbox/.lock`` flock only. This module never touches the
per-workspace lock (``state.acquire_workspace_lock``), so ``worker steer``
works while a run holds that lock. Accepted steers also get one line each
in ``runs/<name>/steers.jsonl`` (who/what/when/state).

WP3: the runner drains pending steers between rounds via
``drain_pending_steers`` (atomic under ``inbox/.lock``) and ``worker steer``
signals the ``_exec`` supervisor with ``notify_runner`` (SIGUSR1 sets a
wake flag there; it never drains by itself, so signals cannot double-drain).
Streaming transports are WP4.
"""
from __future__ import annotations

import contextlib
import fcntl
import getpass
import json
import os
import secrets
import signal
import time
from dataclasses import dataclass
from pathlib import Path

MAX_STEER_BYTES = 65536  # 64 KiB per message (spec C.3)
MAX_QUEUED_STEERS = 16  # pending messages per run
DEFAULT_STEER_TTL = 3600.0  # seconds

TERMINAL_STEER_STATUSES = ("delivered", "acked", "ignored", "rejected",
                           "expired", "cancelled")
_DELIVERED_STATUSES = ("delivered", "acked")


class SteerError(Exception):
    """Invalid steer input or queue state. ``code`` is the CLI exit code."""

    def __init__(self, message, code=2):
        super().__init__(message)
        self.code = code


class SteerTerminalError(SteerError):
    """Run is unknown-terminal: exit 1 (spec C.2/C.3)."""

    def __init__(self, message):
        super().__init__(message, code=1)


class SteerUnsupportedError(SteerError):
    """Requested mode unsupported by the harness: exit 3 (spec B/C.2)."""

    def __init__(self, message):
        super().__init__(message, code=3)


@dataclass
class SteerMessage:
    id: str
    seq: int
    text: str
    name: str = ""
    harness: str = "unknown"
    delivery_mode: str = "between_round"
    status: str = "queued"
    queued_at: float = 0.0
    expires_at: float | None = None
    ttl: float | None = None
    actor: str = "unknown"
    pending_count: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id, "seq": self.seq, "text": self.text,
            "name": self.name, "harness": self.harness,
            "delivery_mode": self.delivery_mode, "status": self.status,
            "queued_at": self.queued_at, "expires_at": self.expires_at,
            "ttl": self.ttl, "actor": self.actor,
            "pending_count": self.pending_count,
        }

    @classmethod
    def from_dict(cls, d) -> "SteerMessage":
        if not isinstance(d, dict):
            return cls(id="", seq=0, text="")
        return cls(
            id=str(d.get("id") or ""), seq=int(d.get("seq") or 0),
            text=d.get("text") or "", name=str(d.get("name") or ""),
            harness=str(d.get("harness") or "unknown"),
            delivery_mode=str(d.get("delivery_mode") or "between_round"),
            status=str(d.get("status") or "queued"),
            queued_at=float(d.get("queued_at") or 0.0),
            expires_at=d.get("expires_at"), ttl=d.get("ttl"),
            actor=str(d.get("actor") or "unknown"),
            pending_count=int(d.get("pending_count") or 0))


def inbox_dir(rd) -> Path:
    return Path(rd) / "inbox"


def pending_dir(rd) -> Path:
    return inbox_dir(rd) / "pending"


def done_dir(rd) -> Path:
    return inbox_dir(rd) / "done"


def steers_log_path(rd) -> Path:
    return Path(rd) / "steers.jsonl"


def inbox_lock_path(rd) -> Path:
    return inbox_dir(rd) / ".lock"


@contextlib.contextmanager
def inbox_lock(rd):
    """Short-lived flock on inbox/.lock ONLY (never the workspace lock)."""
    base = inbox_dir(rd)
    (base / "pending").mkdir(parents=True, exist_ok=True)
    (base / "done").mkdir(parents=True, exist_ok=True)
    fd = os.open(str(inbox_lock_path(rd)), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def _actor() -> str:
    try:
        who = getpass.getuser()
    except Exception:
        who = ""
    return who or os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError, OverflowError):
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_json(path):
    try:
        v = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return v if isinstance(v, dict) else None


def _effective_state(rd):
    """Minimal mirror of state.effective_state (avoids import cycles)."""
    meta = _read_json(Path(rd) / "meta.json")
    done = _read_json(Path(rd) / "done.json")
    if done and done.get("state"):
        return str(done["state"])
    if meta is None:
        return None
    if _pid_alive(meta.get("pid")):
        return "running"
    if meta.get("state") == "running" and meta.get("pid"):
        return "failed"
    if meta.get("state") == "pending":
        return "running"
    return meta.get("state") or "pending"


def _check_not_terminal(rd):
    from .models import TERMINAL_STATES

    state = _effective_state(rd)
    if state in TERMINAL_STATES:
        name = Path(rd).name
        raise SteerTerminalError(
            f"run '{name}' already finished (state={state}); "
            f"use 'worker resume {name} ...' to start a new round")


def _is_expired(payload, now) -> bool:
    exp = payload.get("expires_at")
    return isinstance(exp, (int, float)) and now is not None and exp <= now


def _read_pending(rd, where="pending") -> list:
    """[(path, payload)] sorted by filename; malformed files are skipped."""
    d = pending_dir(rd) if where == "pending" else done_dir(rd)
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.json")):
        payload = _read_json(p)
        if payload is not None and payload.get("id"):
            out.append((p, payload))
    return out


def _read_log(rd) -> list:
    p = steers_log_path(rd)
    if not p.is_file():
        return []
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    records = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue  # tolerate a malformed/truncated trailing line
        if isinstance(rec, dict) and rec.get("id"):
            records.append(rec)
    return records


def _append_log_locked(rd, record) -> None:
    """Append one complete JSONL line. Caller must hold inbox_lock."""
    p = steers_log_path(rd)
    line = json.dumps(record, ensure_ascii=False)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _move_to_done(path) -> None:
    try:
        os.replace(str(path), str(path.parent.parent / "done" / path.name))
    except OSError:
        pass


def _expire_pending_locked(rd, now) -> int:
    """Move TTL-expired pending files to done/ with an expired record."""
    count = 0
    for path, payload in _read_pending(rd):
        if not _is_expired(payload, now):
            continue
        _append_log_locked(rd, {
            "event": "expired", "status": "expired", "id": payload["id"],
            "seq": payload.get("seq"), "ts": now,
            "detail": "ttl expired"})
        _move_to_done(path)
        count += 1
    return count


def _next_seq_locked(rd) -> int:
    best = 0
    for where in ("pending", "done"):
        for path, _payload in _read_pending(rd, where):
            try:
                best = max(best, int(path.name.split("-", 1)[0]))
            except ValueError:
                pass
    for rec in _read_log(rd):
        if rec.get("event") == "queued" and isinstance(rec.get("seq"), int):
            best = max(best, rec["seq"])
    return best + 1


def _find_pending(rd, steer_id):
    for path, payload in _read_pending(rd):
        if payload.get("id") == steer_id:
            return path
    return None


def resolve_delivery_mode(harness, mode="auto", legacy=False,
                        steer_transport=None) -> str:
    """Map (harness capability, requested mode) to a delivery_mode.

    Legacy schema<2 runs have no streaming pipe, so they always resolve
    to between_round. Unknown harnesses (bare enqueue without meta) also
    fall back to between_round except for an explicit mid-turn request.
    """
    wanted = (mode or "auto").strip().lower().replace("-", "_")
    if wanted not in ("auto", "mid_turn", "next_round"):
        raise SteerError(f"invalid steer mode {mode!r}", code=2)
    capability = "between_round"
    if steer_transport == "msp_stdio":
        # WP5: this run was started in opt-in Muse MSP mode (persisted in
        # meta at start time), so it steers mid-turn regardless of the
        # env of this short-lived steer process.
        capability = "mid_turn"
    elif harness and str(harness) != "unknown":
        try:
            from .harnesses import get_adapter

            adapter = get_adapter(harness)
            eff = getattr(adapter, "effective_steer_capability", None)
            capability = eff() if callable(eff) else adapter.steer_capability
        except Exception:
            capability = "between_round"
    if legacy:
        capability = "between_round" if capability != "none" else "none"
    if wanted == "next_round":
        if capability == "none":
            raise SteerUnsupportedError(
                f"harness {harness!r} cannot accept steers "
                f"(capability=none)")
        return "between_round"
    if wanted == "mid_turn":
        if capability in ("mid_turn", "between_turn"):
            return capability
        raise SteerUnsupportedError(
            f"harness {harness!r} does not support mid-turn steering "
            f"(capability={capability}); use --mode next-round")
    # auto
    if capability in ("mid_turn", "between_turn", "between_round"):
        return capability
    raise SteerUnsupportedError(
        f"harness {harness!r} cannot accept steers (capability=none)")


def enqueue_steer(rd, text, mode="auto", ttl=DEFAULT_STEER_TTL,
                  harness=None, legacy=None, actor=None, now=None):
    """Atomically enqueue one steer. Never touches the workspace lock.

    Raises SteerTerminalError (exit 1) on terminal runs,
    SteerUnsupportedError (exit 3) on an unsupported explicit mode, and
    SteerError (exit 2) on empty/oversize text, bad TTL, or a full queue.
    The message text is untrusted: stored verbatim as JSON data only.
    """
    rd = Path(rd)
    if not isinstance(text, str):
        raise SteerError("steer message must be text", code=2)
    clean = text.replace("\x00", "")
    if not clean.strip():
        raise SteerError("empty steer message", code=2)
    nbytes = len(clean.encode("utf-8"))
    if nbytes > MAX_STEER_BYTES:
        raise SteerError(
            f"steer message too large ({nbytes} bytes > {MAX_STEER_BYTES})",
            code=2)
    if ttl is None:
        ttl = DEFAULT_STEER_TTL
    try:
        ttl_value = float(ttl)
    except (TypeError, ValueError):
        raise SteerError(f"invalid ttl {ttl!r}", code=2) from None
    if ttl_value <= 0:
        raise SteerError("ttl must be positive", code=2)
    when = time.time() if now is None else float(now)
    meta = _read_json(rd / "meta.json") or {}
    if harness is None:
        harness = meta.get("harness") or "unknown"
    if legacy is None:
        try:
            version = int(meta.get("schema_version") or 1)
        except (TypeError, ValueError):
            version = 1
        legacy = bool(meta) and version < 2
    who = actor or _actor()
    with inbox_lock(rd):
        _check_not_terminal(rd)
        _expire_pending_locked(rd, when)
        pending = _read_pending(rd)
        if len(pending) >= MAX_QUEUED_STEERS:
            raise SteerError(
                f"steer queue full ({MAX_QUEUED_STEERS} pending for "
                f"{rd.name}); wait for delivery or use 'worker inbox "
                f"{rd.name} --clear'", code=2)
        delivery = resolve_delivery_mode(
            harness, mode, legacy=legacy,
            steer_transport=meta.get("steer_transport"))
        seq = _next_seq_locked(rd)
        sid = secrets.token_hex(4)
        msg = SteerMessage(
            id=sid, seq=seq, text=clean, name=rd.name,
            harness=str(harness), delivery_mode=delivery, status="queued",
            queued_at=when, expires_at=when + ttl_value, ttl=ttl_value,
            actor=who, pending_count=len(pending) + 1)
        payload = json.dumps(msg.to_dict(), ensure_ascii=False)
        final = pending_dir(rd) / f"{seq:06d}-{sid}.json"
        tmp = pending_dir(rd) / f".tmp-{sid}-{os.getpid()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(tmp), str(final))
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        _append_log_locked(rd, {
            "event": "queued", "status": "queued", "id": sid, "seq": seq,
            "name": rd.name, "harness": str(harness),
            "delivery_mode": delivery, "queued_at": when,
            "expires_at": msg.expires_at, "ttl": ttl_value,
            "actor": who, "pid": os.getpid(), "text": clean})
        # The CLI layer (cmd_steer) calls notify_runner(meta.pid) after a
        # successful enqueue: enqueue_steer itself must stay signal-free
        # so in-process/library callers never signal their own process.
    return msg


def _latest_by_id(records):
    latest = {}
    for rec in records:
        latest[rec["id"]] = rec
    return latest


def _entry_from(base, latest_rec, now):
    entry = dict(base)
    if latest_rec is not None:
        status = latest_rec.get("status") or latest_rec.get("event") or ""
        if status:
            entry["status"] = status
        ts = latest_rec.get("ts")
        if ts is not None:
            entry["updated_at"] = ts
        if latest_rec.get("detail") is not None:
            entry["detail"] = latest_rec.get("detail")
        if latest_rec.get("round") is not None:
            entry["round"] = latest_rec.get("round")
    if entry.get("status") == "queued" and _is_expired(entry, now):
        entry["status"] = "expired"
    return entry


def list_steers(rd, include_done=False, now=None) -> list:
    """Pending steers, or (include_done) every steer with latest status."""
    rd = Path(rd)
    when = time.time() if now is None else float(now)
    records = _read_log(rd)
    latest = _latest_by_id(records)
    pending = _read_pending(rd)
    if not include_done:
        return [_entry_from(payload, latest.get(payload["id"]), when)
                for _path, payload in pending]
    entries = {}
    for rec in records:
        if rec.get("event") == "queued" and rec["id"] not in entries:
            entries[rec["id"]] = {
                "id": rec["id"], "seq": rec.get("seq"),
                "text": rec.get("text") or "", "name": rec.get("name") or rd.name,
                "harness": rec.get("harness") or "unknown",
                "delivery_mode": rec.get("delivery_mode") or "between_round",
                "status": "queued", "queued_at": rec.get("queued_at"),
                "expires_at": rec.get("expires_at"), "ttl": rec.get("ttl"),
                "actor": rec.get("actor") or "unknown"}
    for where in ("pending", "done"):
        for _path, payload in _read_pending(rd, where):
            entries.setdefault(payload["id"], dict(payload))
    out = [_entry_from(entry, latest.get(sid), when)
           for sid, entry in entries.items()]
    out.sort(key=lambda e: (e.get("seq") or 0, e.get("queued_at") or 0))
    return out


def summarize_steers(rd, now=None) -> dict:
    """Pending/delivered counters for summary/ps. Read-only (no dirs made)."""
    rd = Path(rd)
    when = time.time() if now is None else float(now)
    pending = sum(1 for _p, payload in _read_pending(rd)
                  if not _is_expired(payload, when))
    latest = _latest_by_id(_read_log(rd))
    delivered = sum(1 for rec in latest.values()
                    if (rec.get("status") or rec.get("event")) in _DELIVERED_STATUSES)
    entries = list_steers(rd, include_done=True, now=when)
    by_status: dict = {}
    for entry in entries:
        key = entry.get("status") or "queued"
        by_status[key] = by_status.get(key, 0) + 1
    return {"steers_pending": pending, "pending": pending,
            "steers_delivered": delivered, "delivered": delivered,
            "total": len(entries), "by_status": by_status}


def peek_pending_steers(rd, now=None) -> list:
    """Read-only: non-expired pending steers in seq order (no mutation).

    The runner uses this to decide whether a between-round drain is due
    and to emit ``steer_queued`` events. It never moves files, so calling
    it on a ``mid_turn`` run leaves the steer queued for WP4.
    """
    rd = Path(rd)
    when = time.time() if now is None else float(now)
    msgs = []
    for _path, payload in _read_pending(rd):
        if _is_expired(payload, when):
            continue
        msgs.append(SteerMessage.from_dict(payload))
    msgs.sort(key=lambda m: m.seq)
    return msgs


def drain_pending_steers(rd, round, now=None) -> list:
    """WP3 between-round drain: atomically consume all pending steers.

    Under one ``inbox/.lock`` hold: TTL-expired steers are recorded
    ``expired`` and skipped; every other pending steer (seq order) gets a
    ``delivered`` record naming the round that absorbed it and moves to
    ``done/``. A concurrent enqueue either lands before the lock (and is
    drained too) or after it (and stays pending for the next round).
    """
    rd = Path(rd)
    when = time.time() if now is None else float(now)
    rnd = int(round)
    with inbox_lock(rd):
        _expire_pending_locked(rd, when)
        messages = []
        for path, payload in _read_pending(rd):
            msg = SteerMessage.from_dict(payload)
            msg.status = "delivered"
            _append_log_locked(rd, {
                "event": "delivered", "status": "delivered",
                "id": msg.id, "seq": msg.seq, "ts": when, "round": rnd,
                "delivery_mode": msg.delivery_mode,
                "detail": f"consumed in round {rnd}"})
            _move_to_done(path)
            messages.append(msg)
        messages.sort(key=lambda m: m.seq)
        return messages


def record_steer_status(rd, steer_id, status, detail=None, round=None):
    """Append a lifecycle transition; terminal statuses move pending->done.

    Returns True when a pending file for this steer was found.
    """
    rd = Path(rd)
    status = str(status or "").strip().replace("\x00", "")
    steer_id = str(steer_id or "").strip()
    if not status:
        raise SteerError("steer status required", code=2)
    if not steer_id:
        raise SteerError("steer id required", code=2)
    detail_text = None if detail is None else str(detail).replace("\x00", "")
    with inbox_lock(rd):
        path = _find_pending(rd, steer_id)
        seq = None
        if path is not None:
            payload = _read_json(path) or {}
            seq = payload.get("seq")
        record = {
            "event": status, "status": status, "id": steer_id, "seq": seq,
            "ts": time.time(), "detail": detail_text}
        if round is not None:
            record["round"] = int(round)
        _append_log_locked(rd, record)
        if path is not None and status in TERMINAL_STEER_STATUSES:
            _move_to_done(path)
        return path is not None


def cancel_pending(rd, reason="cancelled") -> int:
    """Move every pending steer to done/ with a cancelled record."""
    rd = Path(rd)
    reason = str(reason or "cancelled")
    with inbox_lock(rd):
        pending = _read_pending(rd)
        for path, payload in pending:
            _append_log_locked(rd, {
                "event": "cancelled", "status": "cancelled",
                "id": payload["id"], "seq": payload.get("seq"),
                "ts": time.time(), "detail": reason})
            _move_to_done(path)
        return len(pending)


def pop_pending_steers(rd, now=None) -> list:
    """Remove and return valid pending steers in seq order (no status).

    Expired steers are recorded expired and excluded. Returned files are
    moved to done/; the caller records sent/acked/etc. afterwards via
    record_steer_status. The between-round runner uses
    drain_pending_steers instead, which records consumption atomically.
    """
    rd = Path(rd)
    when = time.time() if now is None else float(now)
    with inbox_lock(rd):
        _expire_pending_locked(rd, when)
        messages = []
        for path, payload in _read_pending(rd):
            messages.append(SteerMessage.from_dict(payload))
            _move_to_done(path)
        messages.sort(key=lambda m: m.seq)
        return messages


def notify_runner(pid) -> bool:
    """Best-effort SIGUSR1 to the _exec supervisor pid (WP3 wakeup).

    The _exec/foreground handler only sets a wake flag that the runner
    poll loop checks, so the signal is safe at any time and can never
    drain twice. No-op without SIGUSR1, for a dead pid, and for our own
    pid (an in-process caller must never signal itself).
    """
    sigusr1 = getattr(signal, "SIGUSR1", None)
    if sigusr1 is None or not pid:
        return False
    try:
        target = int(pid)
    except (TypeError, ValueError, OverflowError):
        return False
    if target <= 0 or target == os.getpid():
        return False
    try:
        os.kill(target, sigusr1)
        return True
    except (OSError, OverflowError):
        return False




