"""argparse CLI, subcommand dispatch, exit codes."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

from . import runner, state, steer
from .harnesses import MUSE_MSP_ENV, all_adapters, get_adapter, muse_msp_enabled
from .models import ALL_EFFORTS, canonical_harness
from .worktree import (
    create_worktree, drop_worktree, land_worktree, main_repo_root,
    repo_root, validate_name,
)

HARNESS_CHOICES = ["claude", "agy", "muse", "deepseek", "pi", "codex"]


class WorkerError(Exception):
    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code


def _add_run_options(p, for_start=False):
    p.add_argument("-H", "--harness", default="muse", choices=HARNESS_CHOICES)
    p.add_argument("-m", "--model", default=None)
    p.add_argument("-e", "--effort", default=None, choices=ALL_EFFORTS)
    p.add_argument("-C", "--dir", default=None, dest="dir")
    p.add_argument("-w", "--worktree", default=None)
    p.add_argument("--from", default="HEAD", dest="base_ref")
    p.add_argument("-f", "--file", default=None, dest="file")
    p.add_argument("-v", "--verify", default=None)
    p.add_argument("-t", "--timeout", default=None, type=float)
    p.add_argument("--readonly", action="store_true")
    p.add_argument("-d", "--detach", action="store_true")
    p.add_argument("--name", default=None)
    p.add_argument("--no-repo-rules", action="store_true")
    p.add_argument("--append-prompt", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("--provider", default=None)
    p.add_argument("--dry-run", action="store_true", dest="dry_run")
    if for_start:
        p.add_argument("--no-worktree", action="store_true")


def build_parser():
    parser = argparse.ArgumentParser(prog="worker")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run")
    _add_run_options(p)
    p.add_argument("prompt", nargs="*")

    p = sub.add_parser("start")
    _add_run_options(p, for_start=True)
    p.add_argument("name")
    p.add_argument("prompt", nargs="*")

    p = sub.add_parser("ps")
    p.add_argument("--all", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("wait")
    p.add_argument("name")
    p.add_argument("--poll", type=float, default=0.5)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("summary")
    p.add_argument("name")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("watch")
    p.add_argument("name")
    p.add_argument("-n", type=int, default=25)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("logs")
    p.add_argument("name")
    p.add_argument("--stderr", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--path", action="store_true", dest="path_only")

    p = sub.add_parser("resume")
    p.add_argument("name")
    p.add_argument("-f", "--file", default=None, dest="file")
    p.add_argument("-v", "--verify", default=None)
    p.add_argument("-t", "--timeout", default=None, type=float)
    p.add_argument("-d", "--detach", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--append-prompt", default=None)
    p.add_argument("message", nargs="*")

    p = sub.add_parser("stop")
    p.add_argument("name")

    p = sub.add_parser("land")
    p.add_argument("name")
    p.add_argument("-C", "--dir", default=None, dest="dir")
    p.add_argument("--keep", action="store_true")

    p = sub.add_parser("drop")
    p.add_argument("name")
    p.add_argument("-C", "--dir", default=None, dest="dir")

    p = sub.add_parser("steer")
    p.add_argument("name")
    p.add_argument("--mode", default="auto",
                   choices=["auto", "mid-turn", "next-round"])
    p.add_argument("--ttl", type=float, default=None)
    p.add_argument("-f", "--file", default=None, dest="file")
    p.add_argument("--json", action="store_true")
    p.add_argument("message", nargs="*")

    p = sub.add_parser("inbox")
    p.add_argument("name")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true")
    group.add_argument("--clear", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("harnesses")
    p.add_argument("--json", action="store_true")
    return parser


def _read_prompt(positional, file_arg) -> str:
    if file_arg and positional:
        raise WorkerError("prompt given both positionally and via -f/--file", code=2)
    if file_arg:
        if file_arg == "-":
            text = sys.stdin.read()
        else:
            try:
                text = Path(file_arg).expanduser().read_text(encoding="utf-8")
            except OSError as e:
                raise WorkerError(f"cannot read prompt file {file_arg}: {e}") from None
        text = text.rstrip("\n")
    elif positional:
        text = " ".join(positional)
    elif not sys.stdin.isatty():
        text = sys.stdin.read().rstrip("\n")
    else:
        raise WorkerError(
            "prompt required: pass positional prompt, -f <file>, or pipe stdin",
            code=2)
    if not text.strip():
        raise WorkerError("empty prompt", code=2)
    return text


def _assemble_prompt(prompt, workspace, no_repo_rules, append_prompt) -> str:
    full = prompt
    if not no_repo_rules and workspace:
        rules = Path(workspace) / ".claude" / "ds-worker.md"
        try:
            if rules.is_file():
                full = rules.read_text(encoding="utf-8").rstrip() + "\n\n" + full
        except OSError:
            pass
    if append_prompt:
        full = full + "\n\n" + append_prompt
    return full


def _auto_name(harness_display: str) -> str:
    return f"{harness_display}-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def _resolve_dir(dir_arg) -> Path:
    d = Path(dir_arg).expanduser() if dir_arg else Path.cwd()
    try:
        d = d.resolve(strict=False)
    except OSError:
        d = d.absolute()
    if not d.exists():
        raise WorkerError(f"directory does not exist: {d}")
    return d


def _mask_env(env: dict) -> str:
    if not env:
        return "(none)"
    parts = []
    for k in sorted(env):
        v = str(env[k])
        if any(w in k.upper() for w in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            v = "***"
        parts.append(f"{k}={v}")
    return " ".join(parts)


def _print_summary_for(meta, as_json=False):
    s = state.build_summary(meta)
    if as_json:
        print(json.dumps(s.to_dict(), indent=2))
    else:
        print(state.format_summary(s))
    return s


def _load_or_error(name):
    meta = state.load_meta(name)
    if meta is None:
        raise WorkerError(f"unknown run {name!r}")
    return meta


def _result_exit_code(done) -> int:
    if not done:
        return 1
    ok = done.get("agent_rc") == 0 and done.get("verify_rc") in (None, 0)
    return 0 if ok else 1


def cmd_run(args, force_detach=False, forced_name=None, force_worktree=None):
    harness_display = (getattr(args, "harness", None) or "muse").strip().lower()
    canonical = canonical_harness(harness_display)
    try:
        adapter = get_adapter(canonical)
    except ValueError as e:
        raise WorkerError(str(e), code=2) from None
    target = _resolve_dir(args.dir)
    repo = repo_root(target)
    wt_name = getattr(args, "worktree", None) or force_worktree
    if wt_name:
        try:
            wt_name = validate_name(wt_name)
        except ValueError as e:
            raise WorkerError(str(e), code=2) from None
        if repo is None:
            raise WorkerError("--worktree requires a git repository", code=2)
        workspace = repo / ".ds-worktrees" / wt_name
        if not args.dry_run:
            try:
                workspace = create_worktree(repo, wt_name,
                                            base_ref=getattr(args, "base_ref", "HEAD") or "HEAD")
            except (RuntimeError, ValueError) as e:
                raise WorkerError(str(e)) from None
    else:
        workspace = target
        if repo is not None and target != repo and ".ds-worktrees" in target.parts:
            repo = main_repo_root(target) or repo
    if forced_name:
        name = forced_name
    elif getattr(args, "name", None):
        name = args.name
    elif wt_name:
        name = wt_name
    else:
        name = _auto_name(canonical)
    try:
        name = validate_name(name)
    except ValueError as e:
        raise WorkerError(str(e), code=2) from None
    prompt = _read_prompt(getattr(args, "prompt", []) or [], getattr(args, "file", None))
    full_prompt = _assemble_prompt(prompt, workspace,
                                   getattr(args, "no_repo_rules", False),
                                   getattr(args, "append_prompt", None))
    provider = None
    if canonical == "deepseek":
        provider, model = adapter.resolve_provider_model(
            getattr(args, "model", None), getattr(args, "provider", None))
    else:
        model = adapter.resolve_model(getattr(args, "model", None))
        provider = getattr(args, "provider", None) if canonical in (
            "deepseek", "muse") else None
    effort = getattr(args, "effort", None)
    # Muse defaults to max effort when omitted; other harnesses keep None.
    resolve_effort = getattr(adapter, "resolve_effort", None)
    if resolve_effort is not None:
        effort = resolve_effort(effort)
    elif canonical == "muse" and effort is None:
        effort = "max"
    rd = state.run_dir(name)
    if args.dry_run:
        built = adapter.build(
            prompt=full_prompt, model=model, effort=effort,
            readonly=getattr(args, "readonly", False), cwd=str(workspace),
            run_dir=rd, resume_session_id=None, provider=provider,
            prompt_path=str(rd / "prompt-01.txt"))
        print(f"[worker] dry-run name={name} harness={canonical} "
              f"model={built.model or '-'} effort={effort or '-'}")
        print(f"workspace: {workspace}")
        print(f"command: {shlex.join(built.argv)}")
        print(f"env: {_mask_env(built.env)}")
        return 0

    from .models import RunMeta
    meta = RunMeta(
        name=name, harness=canonical, model=model, effort=effort,
        provider=provider, workspace=str(workspace),
        worktree=wt_name, repo=str(repo) if repo else None,
        readonly=bool(getattr(args, "readonly", False)), state="running",
        verify_cmd=getattr(args, "verify", None),
        timeout=getattr(args, "timeout", None),
        no_repo_rules=bool(getattr(args, "no_repo_rules", False)), round=1,
        schema_version=2,
        steer_transport=("msp_stdio" if canonical == "muse"
                         and muse_msp_enabled()
                         else getattr(adapter, "steer_transport", None)))
    detach = bool(getattr(args, "detach", False)) or force_detach
    lock = None
    if not meta.readonly:
        try:
            lock = state.acquire_workspace_lock(str(workspace), name)
        except state.LockHeldError as e:
            raise WorkerError(str(e)) from None
        if detach:
            lock.release()
            lock = None
    try:
        state.ensure_run_dir(name)
        state.save_meta(meta)
        runner.write_prompt_file(meta, full_prompt)
        if detach:
            pid = runner.spawn_detached(meta)
            if getattr(args, "json", False):
                print(json.dumps({"name": name, "pid": pid, "dir": str(rd),
                                  "detached": True, "state": "running"}))
            else:
                print(f"[worker] detached name={name} pid={pid} dir={rd}")
            return 0
        done = runner.execute(meta, prompt=full_prompt, install_signals=True)
        fresh = state.load_meta(name) or meta
        _print_summary_for(fresh, as_json=bool(getattr(args, "json", False)))
        return _result_exit_code(done)
    finally:
        if lock is not None:
            lock.release()


def cmd_start(args):
    forced_wt = None if getattr(args, "no_worktree", False) else args.name
    return cmd_run(args, force_detach=True, forced_name=args.name,
                   force_worktree=forced_wt)


def cmd_ps(args):
    rows = state.ps_rows()
    if not args.all:
        rows = rows[:20]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    cols = ["NAME", "HARNESS", "MODEL", "EFFORT", "STATE", "ELAPSED",
            "CALLS", "ERR", "WORKTREE"]
    keys = ["name", "harness", "model", "effort", "state", "elapsed",
            "tool_calls", "errors", "worktree"]
    table = [[str(r.get(k, "-")) for k in keys] for r in rows]
    widths = [len(c) for c in cols]
    for row in table:
        for i, v in enumerate(row):
            widths[i] = max(widths[i], len(v))
    def _line(vals):
        return "  ".join(v.ljust(widths[i]) for i, v in enumerate(vals)).rstrip()
    print(_line(cols))
    for row in table:
        print(_line(row))
    return 0


def _wait_for_done(name, poll):
    poll = max(float(poll or 0.5), 0.05)
    dead_since = None
    while True:
        rd = state.run_dir(name)
        done = state.read_done(rd)
        if done:
            return done
        meta = state.load_meta(name)
        pid = meta.pid if meta else None
        if pid and not state.pid_alive(pid):
            if dead_since is None:
                dead_since = time.time()
            elif time.time() - dead_since >= 1.0:
                return state.read_done(rd)
        elif pid:
            dead_since = None
        time.sleep(poll)


def cmd_wait(args):
    _load_or_error(args.name)
    done = _wait_for_done(args.name, args.poll)
    meta = state.load_meta(args.name)
    if meta is not None:
        _print_summary_for(meta, as_json=bool(getattr(args, "json", False)))
    if not done:
        return 1
    return _result_exit_code(done)


def cmd_summary(args):
    meta = _load_or_error(args.name)
    _print_summary_for(meta, as_json=bool(args.json))
    return 0


def _emit_event_json(e):
    print(json.dumps(e.to_jsonl_dict(), ensure_ascii=False), flush=True)


def _watch_json(args, meta):
    """WP1: NDJSON watch over run-NN.events.jsonl (raw fallback for legacy).

    --follow tails incrementally by per-file byte offset instead of
    re-reading and re-parsing every round from byte 0.
    """
    rd = state.run_dir(args.name)
    if not args.follow:
        events = state.collect_normalized_events(meta)
        events = events[-args.n:] if args.n else []
        for e in events:
            _emit_event_json(e)
        return 0
    offsets = {}
    events, offsets = state.tail_events(meta, offsets)
    for e in (events[-args.n:] if args.n else []):
        _emit_event_json(e)
    dead_since = None
    while True:
        cur = state.load_meta(args.name) or meta
        new, offsets = state.tail_events(cur, offsets)
        for e in new:
            _emit_event_json(e)
        if state.read_done(rd):
            new, offsets = state.tail_events(cur, offsets)
            for e in new:
                _emit_event_json(e)
            break
        pid = cur.pid
        if pid and not state.pid_alive(pid):
            if dead_since is None:
                dead_since = time.time()
            elif time.time() - dead_since >= 1.0:
                new, offsets = state.tail_events(cur, offsets)
                for e in new:
                    _emit_event_json(e)
                break
        elif pid:
            dead_since = None
        time.sleep(0.3)
    return 0


def cmd_watch(args):
    meta = _load_or_error(args.name)
    if getattr(args, "json", False):
        return _watch_json(args, meta)
    rd = state.run_dir(args.name)
    if not args.follow:
        for line in state.format_watch_lines(meta, args.n):
            print(line)
        return 0
    events = state.collect_events(meta)
    from .events import format_event
    formatted = [(i, format_event(e)) for i, e in enumerate(events)]
    shown = [(i, l) for i, l in formatted if l]
    for _i, line in shown[-args.n:] if args.n else []:
        print(line, flush=True)
    seen = len(events)
    while True:
        done = state.read_done(rd)
        cur = state.load_meta(args.name) or meta
        events = state.collect_events(cur)
        for i in range(seen, len(events)):
            line = format_event(events[i])
            if line:
                print(line, flush=True)
        seen = len(events)
        if done:
            # Final flush above already printed through the end.
            events = state.collect_events(cur)
            for i in range(seen, len(events)):
                line = format_event(events[i])
                if line:
                    print(line, flush=True)
            break
        meta_now = cur
        if meta_now.pid and not state.pid_alive(meta_now.pid):
            time.sleep(0.3)
            if not state.read_done(rd):
                # Runner died without writing done; stop following.
                if seen >= len(state.collect_events(cur)):
                    break
        time.sleep(0.3)
    return 0


def _emit_text(text):
    if not text:
        return
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")


def cmd_logs(args):
    meta = _load_or_error(args.name)
    rd = state.run_dir(args.name)
    if args.path_only:
        print(rd)
        return 0
    if args.verify:
        p = rd / "verify.log"
        _emit_text(p.read_text(encoding="utf-8", errors="ignore") if p.is_file() else "")
        return 0
    if args.stderr:
        files = state.round_files(rd, suffix=".stderr")
        _emit_text(files[-1].read_text(encoding="utf-8", errors="ignore")
                   if files else "")
        return 0
    for p in state.round_files(rd):
        try:
            _emit_text(p.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    return 0


def cmd_resume(args):
    meta = _load_or_error(args.name)
    prompt = _read_prompt(list(getattr(args, "message", []) or []),
                          getattr(args, "file", None))
    full = _assemble_prompt(prompt, meta.workspace, meta.no_repo_rules,
                            getattr(args, "append_prompt", None))
    meta.round = (meta.round or 1) + 1
    meta.state = "running"
    meta.finished_at = None
    if getattr(args, "verify", None) is not None:
        meta.verify_cmd = args.verify
    if getattr(args, "timeout", None) is not None:
        meta.timeout = args.timeout
    rd = state.run_dir(args.name)
    lock = None
    if not meta.readonly:
        try:
            lock = state.acquire_workspace_lock(meta.workspace, meta.name)
        except state.LockHeldError as e:
            raise WorkerError(str(e)) from None
        if args.detach:
            lock.release()
            lock = None
    try:
        state.save_meta(meta, rd)
        runner.write_prompt_file(meta, full)
        if args.detach:
            pid = runner.spawn_detached(meta)
            if getattr(args, "json", False):
                print(json.dumps({"name": meta.name, "pid": pid, "dir": str(rd),
                                  "detached": True, "state": "running",
                                  "round": meta.round}))
            else:
                print(f"[worker] detached name={meta.name} pid={pid} dir={rd}")
            return 0
        done = runner.execute(meta, prompt=full, install_signals=True)
        fresh = state.load_meta(meta.name) or meta
        _print_summary_for(fresh, as_json=bool(getattr(args, "json", False)))
        return _result_exit_code(done)
    finally:
        if lock is not None:
            lock.release()


def _signal_group(pgid, sig):
    try:
        os.killpg(int(pgid), sig)
        return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        os.kill(int(pgid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _group_alive(pgid) -> bool:
    if not pgid:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except (ProcessLookupError, OSError):
        return state.pid_alive(pgid)


def cmd_stop(args):
    meta = _load_or_error(args.name)
    rd = state.run_dir(args.name)
    done = state.read_done(rd)
    from .models import TERMINAL_STATES
    if done and done.get("state") in TERMINAL_STATES:
        print(f"[worker] {args.name} already {done['state']}")
        return 0
    pgids = []
    if meta.pid:
        pgids.append(int(meta.pid))
    agent_file = rd / "agent.pid"
    try:
        if agent_file.is_file():
            ap = int(agent_file.read_text(encoding="utf-8").strip())
            if ap and ap not in pgids:
                pgids.append(ap)
    except (ValueError, OSError):
        pass
    if not pgids:
        raise WorkerError(f"run {args.name!r} is not running (no pid)")
    for pg in pgids:
        _signal_group(pg, signal.SIGTERM)
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if state.read_done(rd):
            break
        if not any(_group_alive(pg) for pg in pgids):
            break
        time.sleep(0.1)
    if any(_group_alive(pg) for pg in pgids) and not state.read_done(rd):
        for pg in pgids:
            _signal_group(pg, signal.SIGKILL)
        deadline = time.time() + 2.0
        while time.time() < deadline and any(_group_alive(pg) for pg in pgids):
            time.sleep(0.1)
    # Brief grace for the detached runner to write done.json itself.
    deadline = time.time() + 1.0
    while time.time() < deadline and not state.read_done(rd):
        time.sleep(0.05)
    done = state.read_done(rd)
    from .models import TERMINAL_STATES as _TS
    if done and done.get("state") in _TS:
        print(f"[worker] stopped {args.name}")
        return 0
    # _exec died hard without cancelling: do it here (WP3 lifecycle).
    try:
        steer.cancel_pending(rd, reason="run_stopped")
    except Exception:
        pass
    now = time.time()
    started = meta.started_at or meta.created_at or now
    agent_rc = done.get("agent_rc") if done and done.get("agent_rc") is not None else -signal.SIGTERM
    state.write_done(rd, {
        "state": "stopped", "agent_rc": agent_rc,
        "verify_rc": done.get("verify_rc") if done else None,
        "session_id": meta.session_id, "elapsed": max(0.0, now - started),
        "finished_at": now, "round": meta.round, "name": meta.name})
    meta.state = "stopped"
    meta.finished_at = now
    meta.agent_rc = agent_rc
    meta.pid = None
    state.save_meta(meta, rd)
    print(f"[worker] stopped {args.name}")
    return 0


def _repo_for(dir_arg, what="land/drop"):
    target = _resolve_dir(dir_arg)
    main = main_repo_root(target)
    if main is None:
        raise WorkerError(f"{what} requires a git repository (from {target})", code=2)
    return main


def cmd_land(args):
    main = _repo_for(args.dir, "land")
    try:
        validate_name(args.name)
        result = land_worktree(main, args.name, keep=bool(args.keep))
    except ValueError as e:
        raise WorkerError(str(e), code=2) from None
    if result.ok:
        suffix = " (kept worktree)" if args.keep else ""
        print(f"[worker] landed {args.name}{suffix}")
        return 0
    print(f"[worker] land {args.name} failed: {result.message}", file=sys.stderr)
    if result.conflicts:
        print("[worker] conflicting files:", file=sys.stderr)
        for f in result.conflicts:
            print(f"  {f}", file=sys.stderr)
    print(f"[worker] worktree preserved at {result.worktree}", file=sys.stderr)
    return 1


def cmd_drop(args):
    main = _repo_for(args.dir, "drop")
    try:
        validate_name(args.name)
        drop_worktree(main, args.name)
    except ValueError as e:
        raise WorkerError(str(e), code=2) from None
    print(f"[worker] dropped {args.name}")
    return 0


def _validated_run_name(name):
    try:
        return validate_name(name)
    except ValueError as e:
        raise WorkerError(str(e), code=2) from None


def cmd_steer(args):
    """WP2: enqueue a lock-free steer. Exit 1 terminal/unknown, 2 invalid
    input or full queue, 3 unsupported explicit mode (spec C.2)."""
    name = _validated_run_name(args.name)
    meta = _load_or_error(name)
    rd = state.run_dir(name)
    from .models import TERMINAL_STATES

    eff = state.effective_state(meta, state.read_done(rd))
    if eff in TERMINAL_STATES:
        raise WorkerError(
            f"run '{name}' already finished (state={eff}); "
            f"use 'worker resume {name} ...' to start a new round", code=1)
    text = _read_prompt(list(getattr(args, "message", []) or []),
                        getattr(args, "file", None))
    ttl = getattr(args, "ttl", None)
    if ttl is None:
        ttl = steer.DEFAULT_STEER_TTL
    try:
        msg = steer.enqueue_steer(
            rd, text, mode=getattr(args, "mode", "auto"), ttl=ttl,
            harness=meta.harness,
            legacy=(meta.schema_version or 1) < 2)
    except steer.SteerError as e:
        raise WorkerError(str(e), code=e.code) from None
    # WP3 wakeup: signal the _exec supervisor (never the agent pid,
    # never ourselves); its handler only sets a wake flag and the
    # runner drains solely at the round boundary.
    supervisor = meta.pid
    if supervisor and supervisor != meta.agent_pid:
        steer.notify_runner(supervisor)
    if getattr(args, "json", False):
        print(json.dumps({
            "id": msg.id, "seq": msg.seq, "name": name,
            "harness": meta.harness, "delivery_mode": msg.delivery_mode,
            "status": "queued", "queued_at": msg.queued_at,
            "expires_at": msg.expires_at,
            "pending_count": msg.pending_count}, indent=2))
    else:
        print(f"[worker] queued steer #{msg.seq:06d} ({msg.id}) for {name} "
              f"mode={msg.delivery_mode} pending={msg.pending_count}")
    return 0


def cmd_inbox(args):
    """WP2: list pending (or all) steers, or --clear pending ones."""
    name = _validated_run_name(args.name)
    _load_or_error(name)
    rd = state.run_dir(name)
    if getattr(args, "clear", False):
        try:
            cleared = steer.cancel_pending(rd, reason="inbox_clear")
        except steer.SteerError as e:
            raise WorkerError(str(e), code=e.code) from None
        counts = steer.summarize_steers(rd)
        if getattr(args, "json", False):
            print(json.dumps({
                "name": name, "cleared": cleared,
                "pending_count": counts["steers_pending"],
                "steers_pending": counts["steers_pending"],
                "steers_delivered": counts["steers_delivered"]}, indent=2))
        else:
            print(f"[worker] cleared {cleared} pending steer(s) for {name}")
        return 0
    items = steer.list_steers(rd, include_done=bool(getattr(args, "all", False)))
    counts = steer.summarize_steers(rd)
    if getattr(args, "json", False):
        print(json.dumps({
            "name": name, "pending_count": counts["steers_pending"],
            "steers_pending": counts["steers_pending"],
            "steers_delivered": counts["steers_delivered"],
            "count": len(items), "steers": items}, indent=2))
        return 0
    print(f"[worker] inbox {name}: {counts['steers_pending']} pending, "
          f"{counts['steers_delivered']} delivered")
    for item in items:
        seq = item.get("seq")
        label = f"#{seq:06d}" if isinstance(seq, int) else "#------"
        snippet = " ".join(str(item.get("text") or "").split())[:120]
        print(f"{label} {item.get('id') or '-'} {item.get('status') or '-'} "
              f"{item.get('delivery_mode') or '-'}: {snippet}".rstrip())
    return 0


def cmd_harnesses(args):
    rows = []
    for ad in all_adapters():
        ready, status, binary = ad.readiness()
        # WP5: Muse reports effective (env-aware) flags; with streaming
        # off these are exactly the historical exec-mode values.
        eff_cap = getattr(ad, "effective_steer_capability", None)
        eff_tr = getattr(ad, "effective_steer_transport", None)
        eff_ack = getattr(ad, "effective_supports_steer_ack", None)
        eff_fid = getattr(ad, "effective_live_event_fidelity", None)
        row = {
            "name": ad.name, "aliases": list(ad.aliases),
            "binary": binary, "binary_name": ad.binary_name,
            "default_model": ad.default_model,
            "default_provider": ad.default_provider,
            "efforts": list(ad.supported_efforts),
            "ready": ready, "status": status,
            "steer_capability": (eff_cap() if callable(eff_cap)
                                 else getattr(ad, "steer_capability", "between_round")),
            "steer_transport": (eff_tr() if callable(eff_tr)
                                else getattr(ad, "steer_transport", "next_round_resume")),
            "supports_steer_ack": bool(eff_ack() if callable(eff_ack)
                                       else getattr(ad, "supports_steer_ack", False)),
            "live_event_fidelity": (eff_fid() if callable(eff_fid)
                                    else getattr(ad, "live_event_fidelity", "terse")),
        }
        if ad.name == "muse":
            row["streaming_mode"] = muse_msp_enabled()
            row["streaming_env"] = MUSE_MSP_ENV
            row["streaming_steer_capability"] = "mid_turn"
            row["streaming_steer_transport"] = "msp_stdio"
            row["streaming_supports_steer_ack"] = True
            row["streaming_live_event_fidelity"] = "rich"
        rows.append(row)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for r in rows:
        name = r["name"] + (f' ({",".join(r["aliases"])})' if r["aliases"] else "")
        model = r["default_model"] or "-"
        if r["default_provider"]:
            model = f"{r['default_provider']}/{model}"
        print(f"{name:<18} {r['binary'] or '-':<32} model={model:<32} "
              f"efforts={','.join(r['efforts'])} status={r['status']}")
    return 0


_DISPATCH = {
    "run": cmd_run, "start": cmd_start, "ps": cmd_ps, "wait": cmd_wait,
    "summary": cmd_summary, "watch": cmd_watch, "logs": cmd_logs,
    "resume": cmd_resume, "stop": cmd_stop, "land": cmd_land,
    "drop": cmd_drop, "harnesses": cmd_harnesses,
    "steer": cmd_steer, "inbox": cmd_inbox,
}


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = _DISPATCH.get(args.command)
    if handler is None:
        parser.print_help(sys.stderr)
        return 2
    try:
        return int(handler(args) or 0)
    except WorkerError as e:
        print(f"[worker] error: {e}", file=sys.stderr)
        return e.code
    except BrokenPipeError:
        return 1