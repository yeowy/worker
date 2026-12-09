"""Core dataclasses for worker runs, events, and summaries."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum


class EffortLevel(StrEnum):
    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"
    ULTRA = "ultra"


ALL_EFFORTS = [e.value for e in EffortLevel]
HARNESS_NAMES = ("claude", "agy", "muse", "deepseek", "codex")
HARNESS_ALIASES = {"pi": "deepseek"}
RUN_STATES = ("pending", "running", "ok", "failed", "verify-fail", "timeout", "stopped")
TERMINAL_STATES = ("ok", "failed", "verify-fail", "timeout", "stopped")


def canonical_harness(name: str) -> str:
    n = (name or "").strip().lower()
    return HARNESS_ALIASES.get(n, n)


def normalize_effort(effort) -> str | None:
    if effort is None:
        return None
    if isinstance(effort, EffortLevel):
        return effort.value
    return str(effort).strip().lower() or None


@dataclass
class NormalizedEvent:
    kind: str  # session|tool_call|tool_result|error|text|result|usage|run_start|...
    text: str = ""
    tool_name: str | None = None
    is_error: bool = False
    session_id: str | None = None
    usage: dict | None = None
    tool_call_id: str | None = None
    # WP1 normalized-stream envelope (steering spec section D). All optional
    # so raw parsers keep constructing events exactly as before.
    ts: float | None = None
    seq: int | None = None
    round: int | None = None
    harness: str | None = None
    steer_id: str | None = None
    meta: dict | None = None
    raw_offset: int | None = None

    def to_jsonl_dict(self) -> dict:
        """Spec D envelope: every key present, null when irrelevant."""
        text = self.text or ""
        if len(text) > 16384:
            text = text[:16384]
        return {
            "v": 1,
            "ts": self.ts,
            "seq": self.seq,
            "round": self.round,
            "harness": self.harness,
            "kind": self.kind,
            "tool": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "text": text,
            "is_error": bool(self.is_error),
            "session_id": self.session_id,
            "usage": self.usage,
            "steer_id": self.steer_id,
            "meta": self.meta,
            "raw_offset": self.raw_offset,
        }

    @classmethod
    def from_jsonl_dict(cls, d) -> "NormalizedEvent":
        if not isinstance(d, dict):
            return cls("text")
        return cls(
            kind=str(d.get("kind") or "text"),
            text=d.get("text") or "",
            tool_name=d.get("tool") or d.get("tool_name"),
            is_error=bool(d.get("is_error")),
            session_id=d.get("session_id"),
            usage=d.get("usage") if isinstance(d.get("usage"), dict) else None,
            tool_call_id=d.get("tool_call_id"),
            ts=d.get("ts"),
            seq=d.get("seq"),
            round=d.get("round"),
            harness=d.get("harness"),
            steer_id=d.get("steer_id"),
            meta=d.get("meta") if isinstance(d.get("meta"), dict) else None,
            raw_offset=d.get("raw_offset"),
        )


@dataclass
class RunMeta:
    name: str
    harness: str
    model: str | None = None
    effort: str | None = None
    provider: str | None = None
    workspace: str = ""
    worktree: str | None = None
    repo: str | None = None
    readonly: bool = False
    state: str = "pending"
    pid: int | None = None
    agent_pid: int | None = None
    session_id: str | None = None
    verify_cmd: str | None = None
    timeout: float | None = None
    round: int = 1
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    agent_rc: int | None = None
    verify_rc: int | None = None
    no_repo_rules: bool = False
    # WP2 (steering spec C.4): schema 2 adds steer transport + inbox.
    # Legacy meta.json without the field reads back as version 1.
    schema_version: int = 2
    steer_transport: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name, "harness": self.harness, "model": self.model,
            "effort": self.effort, "provider": self.provider,
            "workspace": self.workspace, "worktree": self.worktree,
            "repo": self.repo, "readonly": self.readonly, "state": self.state,
            "pid": self.pid, "agent_pid": self.agent_pid,
            "session_id": self.session_id, "verify_cmd": self.verify_cmd,
            "timeout": self.timeout, "round": self.round,
            "created_at": self.created_at, "started_at": self.started_at,
            "finished_at": self.finished_at, "agent_rc": self.agent_rc,
            "verify_rc": self.verify_rc, "no_repo_rules": self.no_repo_rules,
            "schema_version": self.schema_version,
            "steer_transport": self.steer_transport,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RunMeta":
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in (d or {}).items() if k in known}
        kw.setdefault("name", "unknown")
        kw.setdefault("harness", "unknown")
        if "schema_version" not in (d or {}):
            kw["schema_version"] = 1
        return cls(**kw)


@dataclass
class RunSummary:
    name: str
    harness: str
    model: str | None = None
    effort: str | None = None
    provider: str | None = None
    workspace: str = ""
    worktree: str | None = None
    session_id: str | None = None
    state: str = "pending"
    elapsed: float = 0.0
    tool_calls: int = 0
    errors: int = 0
    usage: dict | None = None
    agent_rc: int | None = None
    verify_rc: int | None = None
    changed_files: list = field(default_factory=list)
    final_text: str = ""
    pid: int | None = None
    round: int = 1
    steers_delivered: int = 0
    steers_pending: int = 0
    steer_note: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name, "harness": self.harness, "model": self.model,
            "effort": self.effort, "provider": self.provider,
            "workspace": self.workspace, "worktree": self.worktree,
            "session_id": self.session_id, "state": self.state,
            "elapsed": self.elapsed, "tool_calls": self.tool_calls,
            "errors": self.errors, "usage": self.usage,
            "agent_rc": self.agent_rc, "verify_rc": self.verify_rc,
            "changed_files": list(self.changed_files),
            "final_text": self.final_text, "pid": self.pid, "round": self.round,
            "steers_delivered": self.steers_delivered,
            "steers_pending": self.steers_pending,
            "steer_note": self.steer_note,
        }
