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
    kind: str  # session|tool_call|tool_result|error|text|result|usage
    text: str = ""
    tool_name: str | None = None
    is_error: bool = False
    session_id: str | None = None
    usage: dict | None = None
    tool_call_id: str | None = None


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
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RunMeta":
        known = {f for f in cls.__dataclass_fields__}
        kw = {k: v for k, v in (d or {}).items() if k in known}
        kw.setdefault("name", "unknown")
        kw.setdefault("harness", "unknown")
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
        }
