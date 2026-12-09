"""Harness adapters: command/env/effort construction for each coding-agent CLI."""
from __future__ import annotations

import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .models import ALL_EFFORTS, canonical_harness, normalize_effort

WORKER_OVERRIDE = (
    "USER OVERRIDE: You are running as a direct headless worker, NOT an "
    "orchestrator. Do NOT call worker, ds, or spawn subagents. Complete "
    "the task directly in this workspace. Do NOT read or write global "
    "agent memory (loom) unless the brief explicitly asks."
)
# Backwards-compatible alias.
AGY_OVERRIDE = WORKER_OVERRIDE
MUSE_HEALTH_URL = "http://127.0.0.1:18421/healthz"


@dataclass
class BuiltCommand:
    argv: list
    env: dict = field(default_factory=dict)
    session_id: str | None = None
    prompt_via: str = "arg"  # arg | stdin | file
    provider: str | None = None
    model: str | None = None
    prompt_prefix: str | None = None


def with_worker_override(prompt) -> str:
    return WORKER_OVERRIDE + "\n\n" + (prompt or "")


def opencode_go_api_key() -> str | None:
    """Resolve OpenCode Go API key from env or ~/.config/opencode-go/api_key."""
    key = os.environ.get("OPENCODE_GO_API_KEY")
    if key:
        return key.strip() or None
    path = Path.home() / ".config" / "opencode-go" / "api_key"
    try:
        if path.is_file():
            val = path.read_text(encoding="utf-8", errors="ignore").strip()
            return val or None
    except OSError:
        return None
    return None


class HarnessAdapter:
    name = "base"
    aliases: tuple = ()
    binary_name = ""
    binary_env_vars: tuple = ()
    default_model: str | None = None
    default_provider: str | None = None
    default_effort: str | None = None
    supported_efforts = ALL_EFFORTS

    def found_binary(self) -> str | None:
        for var in self.binary_env_vars:
            val = os.environ.get(var)
            if val:
                return val
        return shutil.which(self.binary_name)

    def binary_path(self) -> str:
        return self.found_binary() or self.binary_name

    # Back-compat alias.
    def resolve_binary(self) -> str:
        return self.binary_path()

    def resolve_model(self, model: str | None) -> str | None:
        return model or self.default_model

    def resolve_effort(self, effort: str | None) -> str | None:
        return effort if effort is not None else self.default_effort

    def map_effort(self, effort: str | None) -> str | None:
        e = normalize_effort(effort)
        if e is None:
            return None
        return e

    def build(self, prompt, model=None, effort=None, readonly=False, cwd=".",
              run_dir=None, resume_session_id=None, provider=None,
              prompt_path=None) -> BuiltCommand:
        raise NotImplementedError

    def readiness(self):
        """Return (ready, status, binary_display)."""
        found = self.found_binary()
        if not found:
            return False, "binary not found", None
        return True, "ready", found


def _eff_arg(flag, effort, mapped):
    return [flag, mapped] if (effort is not None and mapped) else []


class ClaudeAdapter(HarnessAdapter):
    name = "claude"
    binary_name = "claude"
    binary_env_vars = ("WORKER_BIN_CLAUDE",)
    default_model = None
    _MAP = {"none": None, "minimal": "low", "low": "low", "medium": "medium",
            "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max"}

    def map_effort(self, effort):
        e = normalize_effort(effort)
        return self._MAP.get(e) if e else None

    def build(self, prompt, model=None, effort=None, readonly=False, cwd=".",
              run_dir=None, resume_session_id=None, provider=None,
              prompt_path=None):
        argv = [self.binary_path(), "-p", "--output-format", "stream-json", "--verbose"]
        if readonly:
            argv += ["--permission-mode", "plan", "--allowedTools", "Read,Glob,Grep"]
        else:
            argv += ["--dangerously-skip-permissions"]
        if resume_session_id:
            argv += ["--resume", resume_session_id]
        m = self.resolve_model(model)
        if m:
            argv += ["--model", m]
        argv += _eff_arg("--effort", effort, self.map_effort(effort))
        return BuiltCommand(argv=argv, session_id=resume_session_id,
                            prompt_via="stdin", model=m,
                            prompt_prefix=WORKER_OVERRIDE)


class AgyAdapter(HarnessAdapter):
    name = "agy"
    binary_name = "agy"
    binary_env_vars = ("WORKER_BIN_AGY",)
    default_model = "gemini-4-neon"
    _MAP = {"none": "none", "minimal": "low", "low": "low", "medium": "medium",
            "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max"}

    def map_effort(self, effort):
        e = normalize_effort(effort)
        return self._MAP.get(e) if e else None

    def build(self, prompt, model=None, effort=None, readonly=False, cwd=".",
              run_dir=None, resume_session_id=None, provider=None,
              prompt_path=None):
        full = with_worker_override(prompt)
        argv = [self.binary_path(), "-p", full, "--output-format", "stream-json"]
        argv += ["--mode", "plan"] if readonly else ["--dangerously-skip-permissions"]
        m = self.resolve_model(model)
        argv += ["--model", m]
        argv += _eff_arg("--effort", effort, self.map_effort(effort))
        if resume_session_id:
            argv += ["--resume", resume_session_id]
        return BuiltCommand(argv=argv, session_id=resume_session_id,
                            prompt_via="arg", model=m)


class MuseAdapter(HarnessAdapter):
    name = "muse"
    binary_name = "muse"
    binary_env_vars = ("WORKER_BIN_MUSE",)
    default_model = "muse-ember-1.1-free"
    default_effort = "max"

    def map_effort(self, effort):
        e = normalize_effort(effort)
        return e if e is not None else self.default_effort

    def readiness(self):
        found = self.found_binary()
        if not found:
            return False, "binary not found", None
        try:
            import urllib.request
            with urllib.request.urlopen(MUSE_HEALTH_URL, timeout=1) as resp:
                if getattr(resp, "status", 200) == 200:
                    return True, "ready", found
            return False, f"muse server unreachable ({MUSE_HEALTH_URL})", found
        except Exception:
            return False, f"muse server unreachable ({MUSE_HEALTH_URL})", found

    def build(self, prompt, model=None, effort=None, readonly=False, cwd=".",
              run_dir=None, resume_session_id=None, provider=None,
              prompt_path=None):
        session_id = resume_session_id or str(uuid.uuid4())
        if not prompt_path:
            prompt_path = str(Path(run_dir) / "prompt.txt") if run_dir else "prompt.txt"
        m = self.resolve_model(model)
        resolved_effort = self.resolve_effort(effort)
        argv = [self.binary_path(), "exec", "--json", "--model", m]
        argv += _eff_arg("--reasoning-effort", resolved_effort,
                         self.map_effort(resolved_effort))
        argv += ["--workspace", str(cwd)]
        if readonly:
            argv += ["--trust-workspace", "--disable-approval", "--disable-write",
                     "--disable-shell", "--disable-request-user-input",
                     "--no-foreign-personal-context"]
        else:
            argv += ["--yolo", "--disable-request-user-input",
                     "--no-foreign-personal-context"]
        argv += ["--session-id", session_id, "--prompt-file", str(prompt_path)]
        return BuiltCommand(argv=argv, session_id=session_id,
                            prompt_via="file", model=m)


class DeepSeekAdapter(HarnessAdapter):
    name = "deepseek"
    aliases = ("pi",)
    binary_name = "pi"
    binary_env_vars = ("WORKER_BIN_PI", "WORKER_BIN_DEEPSEEK")
    default_model = "deepseek-v4.1-flash"
    default_provider = "opencode-go"
    _MAP = {"none": "off", "minimal": "minimal", "low": "low", "medium": "medium",
            "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max"}

    def map_effort(self, effort):
        e = normalize_effort(effort)
        return self._MAP.get(e) if e else None

    def resolve_provider_model(self, model=None, provider=None):
        m = model
        p = provider
        if m and "/" in m and not p:
            p, m = m.split("/", 1)
        if not p:
            p = self.default_provider
        if not m:
            m = self.default_model
        return p, m

    def readiness(self):
        found = self.found_binary()
        if not found:
            return False, "binary not found", None
        if os.environ.get("OPENCODE_API_KEY") or opencode_go_api_key():
            return True, "ready", found
        return False, "missing OPENCODE_API_KEY (env or ~/.config/opencode-go/api_key)", found

    def _resume_session_path(self, resume_session_id, session_dir):
        if not resume_session_id:
            return None
        if resume_session_id.endswith(".jsonl") or "/" in resume_session_id:
            return resume_session_id
        sd = Path(session_dir)
        try:
            files = sorted(sd.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        except OSError:
            files = []
        return str(files[-1]) if files else resume_session_id

    def build(self, prompt, model=None, effort=None, readonly=False, cwd=".",
              run_dir=None, resume_session_id=None, provider=None,
              prompt_path=None):
        p, m = self.resolve_provider_model(model, provider)
        session_dir = str(Path(run_dir) / "pi-sessions") if run_dir else "pi-sessions"
        argv = [self.binary_path(), "-p", "--no-mcp", "--mode", "json", "--provider", p, "--model", m]
        argv += _eff_arg("--thinking", effort, self.map_effort(effort))
        if readonly:
            argv += ["--tools", "read,grep,find,ls"]
        sess = self._resume_session_path(resume_session_id, session_dir)
        if sess:
            argv += ["--session", sess]
        else:
            argv += ["--session-dir", session_dir]
        argv += [with_worker_override(prompt)]
        env = {}
        if "OPENCODE_API_KEY" not in os.environ:
            key = opencode_go_api_key()
            if key:
                env["OPENCODE_API_KEY"] = key
        return BuiltCommand(argv=argv, env=env, session_id=resume_session_id,
                            prompt_via="arg", provider=p, model=m)


class CodexAdapter(HarnessAdapter):
    name = "codex"
    binary_name = "codex"
    binary_env_vars = ("WORKER_BIN_CODEX",)
    default_model = None
    _MAP = {"none": None, "minimal": "minimal", "low": "low", "medium": "medium",
            "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max"}

    def map_effort(self, effort):
        e = normalize_effort(effort)
        return self._MAP.get(e) if e else None

    def build(self, prompt, model=None, effort=None, readonly=False, cwd=".",
              run_dir=None, resume_session_id=None, provider=None,
              prompt_path=None):
        m = self.resolve_model(model)
        mapped = self.map_effort(effort) if effort is not None else None
        if resume_session_id:
            argv = [self.binary_path(), "exec", "resume", resume_session_id, "--json"]
        else:
            argv = [self.binary_path(), "exec", "--json"]
        if readonly:
            argv += ["-s", "read-only"]
        else:
            argv += ["--full-auto"]
        if not resume_session_id:
            argv += ["-C", str(cwd)]
        if m:
            argv += ["-m", m]
        if mapped:
            argv += ["-c", f'model_reasoning_effort="{mapped}"']
        argv += ["-"]
        return BuiltCommand(argv=argv, session_id=resume_session_id,
                            prompt_via="stdin", model=m)


_ADAPTERS = {c.name: c() for c in
             (ClaudeAdapter, AgyAdapter, MuseAdapter, DeepSeekAdapter, CodexAdapter)}


def get_adapter(harness: str) -> HarnessAdapter:
    key = canonical_harness(harness)
    try:
        return _ADAPTERS[key]
    except KeyError:
        raise ValueError(f"unknown harness: {harness!r}") from None


def all_adapters():
    return [_ADAPTERS[n] for n in ("claude", "agy", "muse", "deepseek", "codex")]
