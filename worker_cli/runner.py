"""Foreground & detached execution: spawn, timeout, verify, session capture."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import state, steer
from .events import EventWriter, parse_line, snippet, summarize_events
from .harnesses import get_adapter, muse_msp_enabled
from .models import TERMINAL_STATES
from .transports import MuseMspTransport, MspError, msp_line_to_events


def prompt_path_for(rd, rnd: int) -> Path:
    return Path(rd) / f"prompt-{rnd:02d}.txt"


def log_path_for(rd, rnd: int) -> Path:
    return Path(rd) / f"run-{rnd:02d}.jsonl"


def stderr_path_for(rd, rnd: int) -> Path:
    return Path(rd) / f"run-{rnd:02d}.stderr"


def events_path_for(rd, rnd: int) -> Path:
    return state.events_path_for(rd, rnd)


def _file_size(path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


class _RawTail:
    """Incrementally parse new complete raw-log lines into normalized events.

    Only what the raw parsers really extract is emitted (spec D.3): no
    tool names are ever invented for terse harnesses like muse exec.
    """

    def __init__(self, path, harness):
        self.path = Path(path)
        self.harness = harness
        self.offset = 0
        self.raw_lines = 0

    def poll(self, writer, final=False) -> int:
        """Write events for new raw lines; return how many were written."""
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return 0
        if not data:
            return 0
        pieces = data.split(b"\n")
        if final and not data.endswith(b"\n"):
            complete, tail = pieces, b""
        else:
            complete, tail = pieces[:-1], pieces[-1]
        written = 0
        pos = self.offset
        for raw in complete:
            self.raw_lines += 1
            for e in parse_line(self.harness, raw.decode("utf-8", "replace")):
                try:
                    writer.write_event(e, raw_offset=pos)
                    written += 1
                except (OSError, ValueError):
                    pass
            pos += len(raw) + 1
        self.offset = pos + len(tail) if final else pos
        if final and tail:
            self.raw_lines += 1
            for e in parse_line(self.harness, tail.decode("utf-8", "replace")):
                try:
                    writer.write_event(e, raw_offset=pos)
                    written += 1
                except (OSError, ValueError):
                    pass
        return written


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
    kwargs = {}
    if adapter.name == "muse":
        # WP5: a run started in MSP mode stays in MSP mode (persisted in
        # meta.steer_transport); only meta-less direct constructions fall
        # back to the current env switch.
        persisted = getattr(meta, "steer_transport", None)
        kwargs["stream_mode"] = (
            persisted == "msp_stdio") if persisted else muse_msp_enabled()
    return adapter.build(
        prompt=prompt, model=meta.model, effort=meta.effort,
        readonly=meta.readonly, cwd=meta.workspace, run_dir=rd,
        resume_session_id=resume, provider=meta.provider,
        prompt_path=str(prompt_path_for(rd, meta.round)), **kwargs)


def write_verify_sh(meta) -> Path:
    rd = state.ensure_run_dir(meta.name)
    p = rd / "verify.sh"
    cmd = (meta.verify_cmd or "").rstrip()
    p.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + cmd + "\n",
                 encoding="utf-8")
    return p


MAX_AUTO_ROUNDS = 10  # steered continuations per execute() (spec C.3/F6)

_NO_WAKE = object()  # install_wakeup_handler sentinel: not installed


def install_wakeup_handler(control):
    """SIGUSR1 handler that only sets control["steer_wake"] (WP3).

    Safe at any moment: it never drains, kills, or raises, so repeated
    or mistimed signals coalesce into one flag the poll loop checks.
    Returns the previous handler, or _NO_WAKE when unavailable.
    """
    sigusr1 = getattr(signal, "SIGUSR1", None)
    if sigusr1 is None:
        return _NO_WAKE

    def _wake(signum, frame):
        control["steer_wake"] = True

    try:
        return signal.signal(sigusr1, _wake)
    except (ValueError, OSError):
        return _NO_WAKE


def _emit_steer_events(writer, msgs, kind, seen=None, extra_meta=None):
    """Write one steer_* lifecycle event per message (never raises)."""
    for m in msgs or []:
        if seen is not None:
            if m.id in seen:
                continue
            seen.add(m.id)
        if writer is None:
            continue
        meta = {"seq": m.seq, "delivery_mode": m.delivery_mode}
        if extra_meta:
            meta.update(extra_meta)
        try:
            writer.write_lifecycle(
                kind, text=snippet(m.text, 200), steer_id=m.id, meta=meta)
        except (OSError, ValueError):
            pass


def _run_streaming_round(meta, built, prompt, control, deadline, rd, rnd,
                         out_f, err_f, events_writer, seen_steers, env,
                         detached=False):
    """WP5: one ``muse serve`` round over MSP stdio. Returns a result dict.

    Raw server lines are teed verbatim to run-NN.jsonl; MSP notifications
    map live into the events stream (tool_call/tool_result/text/turn_*).
    Pending steers inject via ``turn/steer`` while the turn is active --
    first chance right after the turn/start ack, mirroring the verified
    spike -- and are recorded acked/ignored in steers.jsonl. An unacked
    steer never blocks shutdown.
    """
    started = time.time()
    raw_bytes = 0
    raw_lines = 0

    def on_line(raw, obj):
        nonlocal raw_bytes, raw_lines
        raw_lines += 1
        offset = raw_bytes
        raw_bytes += len(raw) + 1
        try:
            out_f.write(raw + b"\n")
            out_f.flush()
        except (OSError, ValueError):
            pass
        if events_writer is None:
            return
        for e in msp_line_to_events(obj):
            try:
                events_writer.write_event(e, raw_offset=offset)
            except (OSError, ValueError):
                pass

    adapter = get_adapter(meta.harness)
    effort = adapter.map_effort(meta.effort)
    if getattr(built, "provider", None) == "echo":
        effort = None  # echo has no reasoning tiers; keep spike parity
    transport = MuseMspTransport(built.argv, env=env, cwd=meta.workspace,
                                 stderr=err_f, on_line=on_line)
    inflight = {}  # request id -> SteerMessage awaiting its ack
    handled_ids = set()
    timed_out = False
    kill_reason = None
    agent_rc = None

    def _resolve_steer(msg, status, detail, event_kind, meta_extra=None,
                       is_error=False):
        try:
            steer.record_steer_status(rd, msg.id, status, detail=detail)
        except Exception:
            pass
        if events_writer is not None:
            m = {"seq": msg.seq, "transport": "msp_stdio"}
            if meta_extra:
                m.update(meta_extra)
            try:
                events_writer.write_lifecycle(
                    event_kind, text=snippet(msg.text, 200), steer_id=msg.id,
                    is_error=is_error, meta=m)
            except (OSError, ValueError):
                pass

    def _fail_steer(msg, reason):
        _resolve_steer(msg, "ignored", reason, "steer_ignored",
                       {"reason": reason}, is_error=True)

    def _try_inject():
        if transport.turn_completed or not transport.turn_id:
            return
        if control.get("stopped"):
            return
        try:
            pending = steer.peek_pending_steers(rd)
        except Exception:
            return
        for msg in pending:
            if msg.id in handled_ids:
                continue
            _emit_steer_events(events_writer, [msg], "steer_queued",
                               seen=seen_steers)
            try:
                req_id = transport.steer_turn(msg.text)
            except Exception as e:
                handled_ids.add(msg.id)
                _fail_steer(msg, f"steer send failed: {e}")
                continue
            handled_ids.add(msg.id)
            inflight[req_id] = msg
            try:
                steer.record_steer_status(rd, msg.id, "sent",
                                          detail="msp_stdio")
            except Exception:
                pass
            _emit_steer_events(events_writer, [msg], "steer_sent",
                               extra_meta={"transport": "msp_stdio"})

    def _process(objs):
        for o in objs or []:
            rid = o.get("id") if isinstance(o, dict) else None
            msg = inflight.pop(rid, None)
            if msg is None:
                continue
            result = o.get("result") if isinstance(o.get("result"), dict) else None
            if result and result.get("status") == "accepted":
                _resolve_steer(msg, "acked", "accepted", "steer_acked", {
                    "turn_id": result.get("turnId") or transport.turn_id})
            else:
                _fail_steer(msg, f"no ack: {o.get('error') or result}")

    def _remain():
        t = 15.0
        if deadline:
            t = min(t, max(1.0, deadline - time.time()))
        return t

    try:
        transport.start()
        control["agent_pid"] = transport.proc.pid
        meta.agent_pid = transport.proc.pid
        if not detached:
            meta.pid = transport.proc.pid
        state.save_meta(meta, rd)
        (rd / "agent.pid").write_text(
            str(transport.proc.pid) + "\n", encoding="utf-8")
        transport.initialize()
        transport.start_session(
            meta.workspace, session_id=built.session_id,
            resume_session_id=built.session_id if meta.round > 1 else None,
            approval_mode=built.approval_mode or "allowAll",
            model_id=built.model, timeout=_remain())
        transport.start_turn(prompt or "", effort=effort, timeout=_remain())
        _try_inject()
        last_heartbeat = time.time()
        last_steer_check = time.time()
        kill_deadline = None
        while not transport.turn_completed and transport.proc.poll() is None:
            now = time.time()
            objs = transport.poll(0.05)
            _process(objs)
            _wake = control.pop("steer_wake", False)
            if _wake or now - last_steer_check >= 0.25:
                last_steer_check = now
                _try_inject()
            if control.get("stopped") and kill_reason is None:
                kill_reason = "stopped"
                _kill_group(transport.proc.pid, signal.SIGTERM)
                kill_deadline = now + 2.0
            if deadline and now >= deadline and not timed_out:
                timed_out = True
                kill_reason = "timeout"
                _kill_group(transport.proc.pid, signal.SIGTERM)
                kill_deadline = now + 2.0
            if kill_deadline and now >= kill_deadline:
                _kill_group(transport.proc.pid, signal.SIGKILL)
                kill_deadline = now + 2.0
            if (events_writer is not None and not objs
                    and now - last_heartbeat >= 5.0):
                try:
                    events_writer.write_heartbeat(
                        round(now - started, 3), raw_bytes,
                        _file_size(stderr_path_for(rd, rnd)), raw_lines)
                except (OSError, ValueError):
                    pass
                last_heartbeat = now
        drain_end = time.time() + 1.0
        while time.time() < drain_end:
            objs = transport.poll(0.1)
            if not objs:
                break
            _process(objs)
        for msg in list(inflight.values()):
            _fail_steer(msg, "no ack before turn completed")
        inflight.clear()
    except (MspError, OSError) as e:
        if events_writer is not None:
            try:
                events_writer.write_lifecycle(
                    "error", text=f"muse serve transport failed: {e}",
                    is_error=True)
            except (OSError, ValueError):
                pass
        agent_rc = 1
        for msg in list(inflight.values()):
            _fail_steer(msg, f"transport failed: {e}")
        inflight.clear()
    finally:
        rc = transport.shutdown()
        if transport.turn_completed:
            agent_rc = rc if rc is not None else 1
        elif agent_rc is None:
            agent_rc = rc if rc not in (None, 0) else 1
    return {"agent_rc": agent_rc, "timed_out": timed_out,
            "kill_reason": kill_reason, "session_id": transport.session_id,
            "turn_completed": transport.turn_completed}


def _run_round(meta, prompt=None, control=None, install_signals=False,
               detached=False, deadline=None, started_at=None,
               seen_steers=None, consumed_this_round=None,
               steered_this_round=False, auto_rounds=0):
    """Run one round. Returns (info, events_writer) with no verify/done.

    info["action"] is "continue" when a between-round steer drain
    produced the next prompt, else "final" with the round's end state.
    """
    control = control if control is not None else {}
    seen_steers = seen_steers if seen_steers is not None else set()
    rd = state.ensure_run_dir(meta.name)
    rnd = meta.round
    if prompt is None:
        prompt = read_prompt_file(meta)
    prompt_file = write_prompt_file(meta, prompt)
    started = time.time()
    meta.state = "running"
    meta.started_at = started_at if started_at is not None else started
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
    streaming = getattr(built, "transport", None) == "msp_stdio"  # WP5
    sres = None

    stdin_file = None
    out_f = open(log_path_for(rd, rnd), "wb")
    err_f = open(stderr_path_for(rd, rnd), "wb")
    # WP1: normalized live-event stream. Observability must never break a run.
    events_writer = None
    raw_tail = _RawTail(log_path_for(rd, rnd), meta.harness)
    try:
        events_writer = EventWriter(events_path_for(rd, rnd), meta.harness, rnd)
        events_writer.write_lifecycle("run_start", meta={
            "name": meta.name, "model": built.model or meta.model,
            "effort": meta.effort, "workspace": str(meta.workspace),
            "worktree": meta.worktree, "session_id": built.session_id,
            "prompt_preview": snippet(prompt or "", 200)})
        if not streaming:  # MSP turn/started provides this event live
            events_writer.write_lifecycle("turn_start", meta={
                "trigger": "steer" if steered_this_round else (
                    "resume" if rnd > 1 else "initial")})
        if consumed_this_round:
            _emit_steer_events(
                events_writer, consumed_this_round, "steer_consumed",
                extra_meta={"round": rnd, "from_round": rnd - 1})
    except (OSError, ValueError):
        events_writer = None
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
            _wake_old = install_wakeup_handler(control)
            if _wake_old is not _NO_WAKE and hasattr(signal, "SIGUSR1"):
                old_handlers[signal.SIGUSR1] = _wake_old
        timed_out = False
        kill_reason = None
        agent_rc = None
        if streaming:
            eff_deadline = deadline if deadline is not None else (
                started + float(meta.timeout) if meta.timeout else None)
            sres = _run_streaming_round(
                meta, built, prompt, control, eff_deadline, rd, rnd,
                out_f, err_f, events_writer, seen_steers, env,
                detached=detached)
            timed_out = sres["timed_out"]
            kill_reason = sres["kill_reason"]
            agent_rc = sres["agent_rc"]
        else:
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
            try:
                proc = subprocess.Popen(
                    built.argv, cwd=meta.workspace, env=env, stdin=stdin_arg,
                    stdout=out_f, stderr=err_f, start_new_session=True)
            except OSError as e:
                err_f.write(f"worker: failed to exec {built.argv[0] if built.argv else ''}: {e}\n".encode())
                err_f.flush()
                if events_writer is not None:
                    try:
                        events_writer.write_lifecycle(
                            "error", text=f"failed to exec: {e}", is_error=True)
                    except (OSError, ValueError):
                        pass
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
            # Caller supplies one global deadline across steered rounds (F6);
            # the fallback keeps a direct _run_round call self-contained.
            deadline = deadline if deadline is not None else (
                started + float(meta.timeout) if meta.timeout else None)
            last_heartbeat = started
            last_steer_check = started
            while proc is not None and proc.poll() is None:
                now = time.time()
                if events_writer is not None:
                    try:
                        written = raw_tail.poll(events_writer)
                        if written == 0 and now - last_heartbeat >= 5.0:
                            events_writer.write_heartbeat(
                                round(now - started, 3),
                                _file_size(log_path_for(rd, rnd)),
                                _file_size(stderr_path_for(rd, rnd)),
                                raw_tail.raw_lines)
                            last_heartbeat = now
                    except (OSError, ValueError):
                        pass
                # WP3 wakeup: SIGUSR1 (or a 250 ms tick) -> re-check inbox
                # and surface steer_queued live. Peek never drains, so a
                # mid_turn/between_turn steer stays queued for WP4.
                _wake = control.pop("steer_wake", False)
                if _wake or now - last_steer_check >= 0.25:
                    last_steer_check = now
                    try:
                        _emit_steer_events(
                            events_writer, steer.peek_pending_steers(rd),
                            "steer_queued", seen=seen_steers)
                    except Exception:
                        pass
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
    if events_writer is not None:
        try:
            if streaming:
                # MSP turn/completed already emitted turn_end live; only
                # synthesize one when the turn never completed.
                if sres is not None and not sres.get("turn_completed"):
                    events_writer.write_lifecycle("turn_end", meta={
                        "elapsed_s": round(max(0.0, time.time() - started), 3),
                        "stdout_bytes": _file_size(log_path_for(rd, rnd)),
                        "agent_rc": agent_rc})
            else:
                raw_tail.poll(events_writer, final=True)
                events_writer.write_lifecycle("turn_end", meta={
                    "elapsed_s": round(max(0.0, time.time() - started), 3),
                    "stdout_bytes": _file_size(log_path_for(rd, rnd)),
                    "agent_rc": agent_rc})
        except (OSError, ValueError):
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
    if sres is not None and sres.get("session_id"):
        # WP5: the id actually in effect (a resume fallback may differ
        # from the pre-generated built.session_id). Resume keys off this.
        meta.session_id = sres["session_id"]
        state.save_meta(meta, rd)

    if timed_out:
        run_state = "timeout"
    elif kill_reason == "stopped" or control.get("stopped"):
        run_state = "stopped"
    elif agent_rc != 0:
        run_state = "failed"
    else:
        run_state = "ok"

    # WP3 between-round drain (spec B ladder step 3): only a round that
    # exited cleanly, only for between_round harnesses, and always here:
    # before verify_cmd, before done.json, still under the workspace lock
    # (the caller holds it across execute()). Other capabilities leave
    # steers queued for WP4 transports rather than consuming them.
    capability = ("mid_turn" if streaming
                  else getattr(adapter, "steer_capability", "between_round"))
    info = {"action": "final", "final_state": run_state,
            "agent_rc": agent_rc, "rnd": rnd, "consumed": [],
            "next_prompt": None, "steer_note": None, "cancelled": 0,
            "leftover": 0}
    try:
        if run_state == "stopped":
            pending_msgs = steer.peek_pending_steers(rd)
            _emit_steer_events(events_writer, pending_msgs,
                               "steer_queued", seen=seen_steers)
            _emit_steer_events(
                events_writer, pending_msgs, "steer_cancelled",
                extra_meta={"reason": "run_stopped"})
            info["cancelled"] = steer.cancel_pending(
                rd, reason="run_stopped")
        elif run_state == "ok" and capability == "between_round":
            pending_msgs = steer.peek_pending_steers(rd)
            if pending_msgs:
                if deadline and time.time() >= deadline:
                    info["final_state"] = "timeout"
                    info["agent_rc"] = -signal.SIGTERM
                    info["steer_note"] = (
                        "timeout budget reached before steered round; "
                        f"{len(pending_msgs)} steer(s) left queued")
                elif auto_rounds >= MAX_AUTO_ROUNDS:
                    info["steer_note"] = (
                        f"auto-round cap ({MAX_AUTO_ROUNDS}) reached; "
                        f"{len(pending_msgs)} steer(s) left queued")
                else:
                    _emit_steer_events(events_writer, pending_msgs,
                                       "steer_queued", seen=seen_steers)
                    consumed = steer.drain_pending_steers(rd, rnd + 1)
                    if consumed:
                        for m in consumed:
                            seen_steers.add(m.id)
                        info["action"] = "continue"
                        info["consumed"] = consumed
                        info["next_prompt"] = "\n\n".join(
                            m.text for m in consumed)
        if info["action"] == "final":
            leftover_msgs = steer.peek_pending_steers(rd)
            info["leftover"] = len(leftover_msgs)
            if info["leftover"] and not info["steer_note"]:
                if info["final_state"] == "timeout":
                    info["steer_note"] = (
                        f"run timed out with {info['leftover']} "
                        "steer(s) queued")
                elif info["final_state"] == "ok" and (
                        capability != "between_round"):
                    info["steer_note"] = (
                        f"{info['leftover']} steer(s) left queued "
                        f"(capability={capability}); not delivered "
                        "between rounds")
                else:
                    info["steer_note"] = (
                        f"{info['leftover']} steer(s) left queued")
    except Exception:
        # Steering must never crash a completed round.
        if info["action"] == "continue":
            info["action"] = "final"
    return info, events_writer


def execute(meta, prompt=None, control=None, install_signals=False,
            detached=False) -> dict:
    """Run rounds until done. Returns the done dict (also written).

    WP3: a clean round on a between_round harness with pending steers
    auto-continues into the next round (capped by MAX_AUTO_ROUNDS)
    before verify_cmd/done.json. meta.timeout is one global budget
    across all rounds. A no-steer run is exactly the old single round.
    """
    control = control if control is not None else {}
    rd = state.ensure_run_dir(meta.name)
    global_started = time.time()
    global_deadline = (global_started + float(meta.timeout)
                       if meta.timeout else None)
    seen_steers: set = set()
    consumed_next: list = []
    current_prompt = prompt
    auto_rounds = 0
    info = None
    events_writer = None
    while True:
        info, events_writer = _run_round(
            meta, prompt=current_prompt, control=control,
            install_signals=install_signals, detached=detached,
            deadline=global_deadline, started_at=global_started,
            seen_steers=seen_steers, consumed_this_round=consumed_next,
            steered_this_round=bool(consumed_next),
            auto_rounds=auto_rounds)
        if info.get("action") != "continue":
            break
        if events_writer is not None:
            events_writer.close()
            events_writer = None
        auto_rounds += 1
        meta.round = int(info["rnd"]) + 1
        consumed_next = info["consumed"]
        current_prompt = info["next_prompt"]

    run_state = info["final_state"]
    agent_rc = info["agent_rc"]
    rnd = info["rnd"]
    verify_rc = None
    if run_state == "ok" and meta.verify_cmd:
        if events_writer is not None:
            try:
                events_writer.write_lifecycle(
                    "verify_start", meta={"cmd": meta.verify_cmd})
            except (OSError, ValueError):
                pass
        vsh = write_verify_sh(meta)
        _vstart = time.time()
        with open(rd / "verify.log", "ab") as vf:
            vr = subprocess.run(["bash", str(vsh)], cwd=meta.workspace,
                                stdout=vf, stderr=subprocess.STDOUT)
        verify_rc = vr.returncode
        run_state = "ok" if verify_rc == 0 else "verify-fail"
        if events_writer is not None:
            try:
                events_writer.write_lifecycle(
                    "verify_end", is_error=verify_rc != 0, meta={
                        "cmd": meta.verify_cmd, "rc": verify_rc,
                        "elapsed_s": round(time.time() - _vstart, 3)})
            except (OSError, ValueError):
                pass

    finished = time.time()
    elapsed = max(0.0, finished - global_started)
    meta.state = run_state
    meta.started_at = global_started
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
    if auto_rounds:
        done["auto_rounds"] = auto_rounds
    if info.get("cancelled"):
        done["steers_cancelled"] = info["cancelled"]
    if info.get("leftover"):
        done["steers_pending"] = info["leftover"]
    if info.get("steer_note"):
        done["steer_note"] = info["steer_note"]
    if events_writer is not None:
        try:
            events_writer.write_lifecycle(
                "run_end", is_error=run_state != "ok", meta={
                    "state": run_state, "agent_rc": agent_rc,
                    "verify_rc": verify_rc, "elapsed_s": elapsed,
                    "rounds": rnd})
        except (OSError, ValueError):
            pass
        finally:
            events_writer.close()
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
