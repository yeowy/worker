"""Streaming transports (steering spec section C, WP5: Muse MSP).

MuseMspTransport speaks MSP (JSON-RPC 2.0) to ``muse serve`` over stdio.
Framing is bare NDJSON (LF-delimited, no Content-Length), verified by the
WP5 spike against ``muse serve --provider echo``: ``initialize`` ->
``initialized`` -> ``session/start`` (UUIDv7 ids, approval mode on the
wire) -> ``turn/start`` -> ``turn/steer`` with ``expectedTurnId`` and a
UUIDv7 ``commandId``. ``item/started|delta|completed`` notifications flow
on the same stream; the transport dispatches every line through the
``on_line`` callback (raw tee + event mapping in the runner) and tracks
responses by request id. Shutdown closes stdin first (clean EOF exit),
then escalates to SIGTERM/SIGKILL on the process group; it never hangs.
"""
from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import time

from .models import NormalizedEvent


def uuid7() -> str:
    """Time-ordered UUIDv7 (MSP command/session ids must be UUIDv7)."""
    b = bytearray(os.urandom(16))
    b[0:6] = int(time.time() * 1000).to_bytes(6, "big")
    b[6] = (b[6] & 0x0F) | 0x70
    b[8] = (b[8] & 0x3F) | 0x80
    h = b.hex()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(v)


class MspError(Exception):
    """MSP handshake/command failure (error response, EOF, or timeout)."""


def _tool_fields(item):
    name = item.get("tool") or item.get("name") or item.get("toolName") or "tool"
    text = item.get("args") or item.get("commandText") or item.get("input") or ""
    cid = item.get("callId") or item.get("itemId")
    return str(name), _s(text), (str(cid) if cid else None)


def _tool_result_text(item):
    for k in ("visibleOutput", "output", "result", "failureReason", "message"):
        v = item.get(k)
        if v:
            return _s(v)
    return ""


def msp_line_to_events(obj) -> list:
    """Map one MSP line (notification or response) to NormalizedEvents.

    Stateless by design so the raw-log parser (events._parse_muse) and the
    live streaming reader share identical mapping: toolCall started ->
    tool_call, toolCall completed -> tool_result/error, agentMessage
    deltas -> live text fragments, agentMessage completed -> full text,
    turn/started|completed -> turn_start/turn_end (+ usage), session
    start responses/notifications -> session. Unknowns are ignored, never
    fabricated (spec D).
    """
    if not isinstance(obj, dict):
        return []
    result = obj.get("result") if isinstance(obj.get("result"), dict) else {}
    sess = result.get("session") if isinstance(result.get("session"), dict) else None
    if sess and sess.get("sessionId"):
        return [NormalizedEvent("session", session_id=str(sess["sessionId"]))]
    method = obj.get("method")
    if not isinstance(method, str):
        return []
    params = obj.get("params") if isinstance(obj.get("params"), dict) else {}
    if method == "item/started":
        item = params.get("item") if isinstance(params.get("item"), dict) else {}
        if item.get("kind") == "toolCall":
            name, text, cid = _tool_fields(item)
            return [NormalizedEvent("tool_call", text=text, tool_name=name,
                                    tool_call_id=cid)]
        return []
    if method == "item/delta":
        if params.get("field") in (None, "text"):
            delta = params.get("delta")
            if isinstance(delta, str) and delta:
                return [NormalizedEvent(
                    "text", text=delta,
                    meta={"item_id": params.get("itemId"), "msp_delta": True})]
        return []
    if method == "item/completed":
        item = params.get("item") if isinstance(params.get("item"), dict) else {}
        kind = item.get("kind")
        if kind == "toolCall":
            name, _args, cid = _tool_fields(item)
            status = item.get("status")
            is_err = bool(
                (status is not None and status != "completed")
                or item.get("exitCode") not in (None, 0)
                or item.get("failureKind") or item.get("error"))
            return [NormalizedEvent(
                "error" if is_err else "tool_result",
                text=_tool_result_text(item), tool_name=name,
                is_error=is_err, tool_call_id=cid)]
        if kind == "agentMessage":
            text = item.get("text")
            if isinstance(text, str) and text:
                return [NormalizedEvent(
                    "text", text=text,
                    meta={"item_id": item.get("itemId"), "msp_final": True})]
            return []
        return []
    if method == "turn/started":
        return [NormalizedEvent("turn_start", meta={
            "turn_id": params.get("turnId"), "trigger": "initial"})]
    if method == "turn/completed":
        out = []
        usage = params.get("usage") if isinstance(params.get("usage"), dict) else None
        if usage:
            nums = {k: v for k, v in usage.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)}
            if any(nums.values()):
                out.append(NormalizedEvent("usage", usage=nums))
        terminal = params.get("terminal")
        meta = {"turn_id": params.get("turnId"), "terminal": terminal}
        if isinstance(params.get("durationMs"), (int, float)):
            meta["duration_s"] = round(params["durationMs"] / 1000.0, 3)
        out.append(NormalizedEvent(
            "turn_end", is_error=bool(terminal and terminal != "completed"),
            meta=meta))
        return out
    if method == "session/started":
        s = params.get("session") if isinstance(params.get("session"), dict) else {}
        if s.get("sessionId"):
            return [NormalizedEvent("session", session_id=str(s["sessionId"]))]
        return []
    # session/tokenUsage is covered by turn/completed usage above; other
    # notifications (statusChanged, foregroundCompleted, updated, ...)
    # carry no normalized event here.
    return []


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


class MuseMspTransport:
    """One ``muse serve`` child: handshake, one session, turns and steers.

    ``argv`` is the full serve command (see MuseAdapter.build). Lines are
    read with a buffered select loop (the spike's Ndjson reader): complete
    LF lines are dispatched to ``on_line(raw_bytes, obj)``; JSON-RPC
    responses are also recorded by request id for request/response calls
    and steer acknowledgement checks.
    """

    def __init__(self, argv, env=None, cwd=".", stderr=None, extra_args=(),
                 on_line=None):
        self.argv = list(argv) + list(extra_args)
        self.env = env
        self.cwd = cwd
        self.stderr = stderr
        self.on_line = on_line
        self.proc = None
        self.session_id = None
        self.turn_id = None
        self.turn_completed = False
        self.turn_terminal = None
        self._next_id = 1
        self._buf = b""
        self._responses = {}
        self._eof = False
        self._shutdown_done = False

    # -- lifecycle ------------------------------------------------------
    def start(self):
        if self.proc is not None:
            return self.proc
        self.proc = subprocess.Popen(
            self.argv, cwd=self.cwd or None, env=self.env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr if self.stderr is not None else subprocess.DEVNULL,
            start_new_session=True)
        return self.proc

    def terminate(self, sig=signal.SIGTERM):
        if self.proc is not None:
            _kill_group(self.proc.pid, sig)

    def shutdown(self, timeout=5.0) -> int | None:
        """Close stdin, then escalate SIGTERM/SIGKILL. Never hangs/raises."""
        if self._shutdown_done:
            return self.proc.returncode if self.proc else None
        self._shutdown_done = True
        proc = self.proc
        if proc is None:
            return None
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        rc = None
        try:
            rc = proc.wait(timeout=max(0.5, float(timeout)))
        except subprocess.TimeoutExpired:
            _kill_group(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                _kill_group(proc.pid, signal.SIGKILL)
                try:
                    rc = proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        rc = proc.wait(timeout=2.0)
                    except Exception:
                        rc = proc.returncode
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except (OSError, ValueError):
                pass
        return rc

    # -- wire -----------------------------------------------------------
    def _send(self, obj):
        if self.proc is None or self.proc.stdin is None:
            raise MspError("muse serve process is not running")
        try:
            self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            raise MspError(f"failed to write to muse serve: {e}") from None

    def _readline(self, timeout):
        """Next LF-terminated line (bytes, no LF), or None on timeout/EOF."""
        if self._eof:
            return None
        deadline = time.time() + max(0.0, float(timeout))
        while b"\n" not in self._buf:
            left = deadline - time.time()
            if left <= 0:
                return None
            fd = self.proc.stdout.fileno()
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                return None
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                self._eof = True
                return None
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line

    def _dispatch(self, raw):
        try:
            obj = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            return None
        if not isinstance(obj, dict):
            return None
        if self.on_line is not None:
            try:
                self.on_line(raw, obj)
            except Exception:
                pass  # observability must never break the wire loop
        method = obj.get("method")
        params = obj.get("params") if isinstance(obj.get("params"), dict) else {}
        if method == "turn/started" and params.get("turnId"):
            self.turn_id = str(params["turnId"])
        elif method == "turn/completed":
            self.turn_completed = True
            self.turn_terminal = params.get("terminal")
            if params.get("turnId"):
                self.turn_id = str(params["turnId"])
        if "id" in obj and ("result" in obj or "error" in obj):
            self._responses[obj["id"]] = obj
        return obj

    def _request_id(self):
        rid = self._next_id
        self._next_id += 1
        return rid

    def request(self, method, params, timeout=15.0):
        """Send a request and wait for its response (dispatching lines)."""
        rid = self._request_id()
        self._send({"jsonrpc": "2.0", "id": rid, "method": method,
                    "params": params or {}})
        deadline = time.time() + max(0.1, float(timeout))
        while time.time() < deadline:
            if rid in self._responses:
                break
            raw = self._readline(deadline - time.time())
            if raw is None:
                break
            self._dispatch(raw)
        resp = self._responses.get(rid)
        if resp is None:
            raise MspError(f"{method}: no response within {timeout:g}s "
                           f"(eof={self._eof})")
        if resp.get("error"):
            err = resp["error"] if isinstance(resp["error"], dict) else {}
            raise MspError(f"{method} failed: "
                           f"{err.get('message') or _s(resp['error'])}")
        result = resp.get("result")
        return result if isinstance(result, dict) else {}

    def poll(self, timeout=0.1) -> list:
        """Read available lines (blocking up to timeout); return objects."""
        out = []
        raw = self._readline(timeout)
        if raw is not None:
            obj = self._dispatch(raw)
            if obj is not None:
                out.append(obj)
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            obj = self._dispatch(line)
            if obj is not None:
                out.append(obj)
        return out

    def response_for(self, request_id):
        return self._responses.get(request_id)

    # -- MSP verbs --------------------------------------------------------
    def initialize(self, client_name="worker", client_version="0.1.0"):
        result = self.request("initialize", {
            "clientInfo": {"name": client_name, "version": client_version}})
        self._send({"jsonrpc": "2.0", "method": "initialized"})
        return result

    def start_session(self, workspace_root, session_id=None,
                      resume_session_id=None, approval_mode="allowAll",
                      model_id=None, timeout=15.0):
        """Resume the given session when possible, else start a new one.

        session/start requires a UUIDv7 sessionId (the server rejects
        other shapes), so a fresh start uses the caller-supplied UUIDv7
        or mints one. A resume targets the durable session log; when it
        fails (unknown/ephemeral session) we fall back to a fresh start
        and ``self.session_id`` records the id actually in effect.
        """
        if resume_session_id:
            try:
                result = self.request("session/resume", {
                    "commandId": uuid7(), "sessionId": str(resume_session_id)},
                    timeout=timeout)
                sess = result.get("session") if isinstance(
                    result.get("session"), dict) else {}
                self.session_id = str(sess.get("sessionId")
                                      or resume_session_id)
                return sess
            except MspError:
                pass  # fall back to a fresh session below
        sid = str(session_id) if session_id else uuid7()
        params = {"commandId": uuid7(), "sessionId": sid,
                  "approvalMode": approval_mode,
                  "workspaceRoot": str(workspace_root)}
        if model_id:
            params["modelId"] = model_id
        result = self.request("session/start", params, timeout=timeout)
        sess = result.get("session") if isinstance(result.get("session"), dict) else {}
        self.session_id = str(sess.get("sessionId") or sess.get("id") or sid)
        return sess

    def start_turn(self, text, effort=None, timeout=15.0):
        if not self.session_id:
            raise MspError("turn/start before session/start")
        params = {"commandId": uuid7(), "sessionId": self.session_id,
                  "input": [{"type": "text", "text": text or ""}]}
        if effort:
            params["reasoningEffort"] = effort
        result = self.request("turn/start", params, timeout=timeout)
        if result.get("turnId"):
            self.turn_id = str(result["turnId"])
        if not self.turn_id:
            raise MspError("turn/start returned no turnId")
        return self.turn_id

    def steer_turn(self, text, effort=None):
        """Send turn/steer without waiting; returns the JSON-RPC request id.

        The ack (result.status == "accepted") arrives as a response line;
        poll()/response_for() surface it. Raises MspError when no turn is
        active to steer.
        """
        if not self.session_id or not self.turn_id or self.turn_completed:
            raise MspError("turn/steer with no active turn")
        rid = self._request_id()
        params = {"commandId": uuid7(), "expectedTurnId": self.turn_id,
                  "sessionId": self.session_id,
                  "input": [{"type": "text", "text": text or ""}]}
        if effort:
            params["reasoningEffort"] = effort
        self._send({"jsonrpc": "2.0", "id": rid, "method": "turn/steer",
                    "params": params})
        return rid
