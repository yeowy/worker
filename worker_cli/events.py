"""JSONL parsers for all five harnesses -> NormalizedEvent + summary."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .models import NormalizedEvent, canonical_harness


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(v)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if isinstance(b.get("text"), str):
                    parts.append(b["text"])
                elif isinstance(b.get("content"), str):
                    parts.append(b["content"])
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    if isinstance(content, dict):
        return _content_text(content.get("content") or content.get("text") or "")
    return _s(content) if content else ""


def parse_line(harness: str, line: str) -> list:
    line = (line or "").strip()
    if not line:
        return []
    try:
        obj = json.loads(line)
    except (ValueError, TypeError):
        return []
    if not isinstance(obj, dict):
        return []
    h = canonical_harness(harness)
    try:
        if h == "claude":
            return _parse_claude(obj)
        if h == "agy":
            return _parse_agy(obj)
        if h == "muse":
            return _parse_muse(obj)
        if h == "deepseek":
            return _parse_pi(obj)
        if h == "codex":
            return _parse_codex(obj)
    except Exception:
        return []
    return []


def parse_text(harness: str, text: str) -> list:
    out = []
    for line in (text or "").splitlines():
        out.extend(parse_line(harness, line))
    return out


def parse_events(harness: str, lines) -> list:
    if isinstance(lines, str):
        return parse_text(harness, lines)
    out = []
    for line in lines or []:
        out.extend(parse_line(harness, line))
    return out


def _parse_claude(obj):
    out = []
    t = obj.get("type")
    sid = obj.get("session_id") or obj.get("sessionId")
    if t in ("system", "result") and sid:
        out.append(NormalizedEvent("session", session_id=str(sid)))
    if t == "assistant":
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        if isinstance(msg.get("usage"), dict):
            out.append(NormalizedEvent("usage", usage=msg["usage"]))
        for b in msg.get("content") or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use":
                out.append(NormalizedEvent(
                    "tool_call", text=_s(b.get("input")),
                    tool_name=b.get("name") or "tool",
                    tool_call_id=str(b["id"]) if b.get("id") else None))
            elif b.get("type") == "text" and b.get("text"):
                out.append(NormalizedEvent("text", text=str(b["text"])))
    elif t == "user":
        msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
        for b in msg.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                err = bool(b.get("is_error"))
                out.append(NormalizedEvent(
                    "error" if err else "tool_result",
                    text=_content_text(b.get("content")), is_error=err,
                    tool_name=b.get("tool_name"),
                    tool_call_id=str(b["tool_use_id"]) if b.get("tool_use_id") else None))
    elif t == "result":
        if isinstance(obj.get("usage"), dict):
            out.append(NormalizedEvent("usage", usage=obj["usage"]))
        txt = obj.get("result") if isinstance(obj.get("result"), str) else _s(obj.get("result"))
        if txt:
            out.append(NormalizedEvent("result", text=txt,
                                       is_error=bool(obj.get("is_error"))))
        if obj.get("is_error"):
            out.append(NormalizedEvent("error", text=txt or "claude result error",
                                       is_error=True))
    return out


def _parse_agy(obj):
    out = []
    ev = obj.get("event")
    if ev == "init":
        sid = obj.get("conversation_id") or obj.get("session_id") or obj.get("id")
        if sid:
            out.append(NormalizedEvent("session", session_id=str(sid)))
        return out
    if ev == "step_update":
        su = obj.get("step_update") if isinstance(obj.get("step_update"), dict) else {}
        state = su.get("state")
        if su.get("step_type") == "tool" and state == "DONE":
            ti = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
            output = _s(ti.get("output"))
            params = ti.get("parameters")
            text = (_s(params) + " " + output).strip()
            err = "exited with code" in output and "exited with code 0" not in output
            name = ti.get("tool_name") or su.get("tool_name") or "tool"
            cid = str(ti["id"]) if ti.get("id") else (str(su["id"]) if su.get("id") else None)
            out.append(NormalizedEvent("tool_call", text=text, tool_name=str(name),
                                       is_error=err, tool_call_id=cid))
            if err:
                out.append(NormalizedEvent("error", text=output, tool_name=str(name),
                                           is_error=True, tool_call_id=cid))
        elif su.get("step_type") == "agent_response" and state == "DONE":
            txt = su.get("text_delta") or su.get("text") or ""
            if isinstance(su.get("usage"), dict):
                out.append(NormalizedEvent("usage", usage=su["usage"]))
            if txt:
                out.append(NormalizedEvent("text", text=_s(txt)))
    if isinstance(obj.get("usage"), dict) and ev != "step_update":
        out.append(NormalizedEvent("usage", usage=obj["usage"]))
    return out


def _candidates(obj):
    out = [obj]
    for k in ("payload", "event", "data", "message", "record"):
        v = obj.get(k)
        if isinstance(v, dict):
            out.append(v)
    return out


def _parse_muse(obj):
    # WP5: MSP lines tee'd from `muse serve` share the transports mapper
    # so summaries over the raw log match the live events stream.
    if isinstance(obj.get("method"), str) or isinstance(
            (obj.get("result") or {}).get("session"), dict):
        from .transports import msp_line_to_events
        return msp_line_to_events(obj)
    out = []
    sid = None
    stream = obj.get("stream") if isinstance(obj.get("stream"), dict) else {}
    if stream.get("id"):
        sid = str(stream["id"])
    elif obj.get("session_id") or obj.get("sessionId"):
        sid = str(obj.get("session_id") or obj.get("sessionId"))
    if sid:
        out.append(NormalizedEvent("session", session_id=sid))
    for cand in _candidates(obj):
        if isinstance(cand.get("usage"), dict):
            out.append(NormalizedEvent("usage", usage=cand["usage"]))
        typ = str(cand.get("type") or cand.get("event_type") or cand.get("kind") or "")
        tlow = typ.lower()
        name = cand.get("tool_name") or cand.get("tool")
        if not name and "tool" in tlow:
            name = cand.get("name")
        err_raw = cand.get("error")
        is_err = bool(cand.get("is_error") or cand.get("isError") or err_raw)
        # Block lists (message.content style) inside a candidate.
        content = cand.get("content")
        if isinstance(content, list) and "tool" not in tlow:
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    out.append(NormalizedEvent(
                        "tool_call", text=_s(b.get("input")),
                        tool_name=str(b.get("name") or "tool"),
                        tool_call_id=str(b["id"]) if b.get("id") else None))
                elif b.get("type") == "text" and b.get("text"):
                    out.append(NormalizedEvent("text", text=str(b["text"])))
            continue
        text_val = ""
        for key in ("text", "delta", "output_text"):
            if isinstance(cand.get(key), str) and cand.get(key):
                text_val = cand[key]
                break
        if not text_val and isinstance(cand.get("content"), str):
            text_val = cand["content"]
        detail = _s(cand.get("arguments") or cand.get("input") or cand.get("args") or "")
        result_text = _s(cand.get("result") or cand.get("output") or "")
        if name and "tool" in tlow:
            if "result" in tlow:
                out.append(NormalizedEvent(
                    "error" if is_err else "tool_result",
                    text=text_val or result_text or _s(err_raw),
                    tool_name=str(name), is_error=is_err,
                    tool_call_id=str(cand["id"]) if cand.get("id") else None))
            else:
                out.append(NormalizedEvent(
                    "tool_call", text=detail or text_val, tool_name=str(name),
                    tool_call_id=str(cand["id"]) if cand.get("id") else None))
        elif name and cand.get("tool_name"):
            if is_err and ("result" in tlow or result_text):
                out.append(NormalizedEvent("error", text=err_text(err_raw) or result_text,
                                           tool_name=str(name), is_error=True))
            else:
                out.append(NormalizedEvent("tool_call", text=detail or text_val,
                                           tool_name=str(name)))
        elif is_err and err_raw and not text_val:
            out.append(NormalizedEvent("error", text=err_text(err_raw), is_error=True))
        elif text_val and "tool" not in tlow:
            kind = "result" if ("final" in tlow or "result" in tlow) else "text"
            if obj.get("record_type") in ("event", None) or kind == "result":
                out.append(NormalizedEvent(kind, text=text_val,
                                           is_error=is_err and kind == "result"))
                if is_err and kind == "result":
                    out.append(NormalizedEvent("error", text=text_val, is_error=True))
    return out


def err_text(v) -> str:
    if isinstance(v, dict):
        return str(v.get("message") or _s(v))
    return _s(v)


def _pi_message_events(msg, final=False):
    out = []
    if not isinstance(msg, dict):
        return out
    if isinstance(msg.get("usage"), dict):
        out.append(NormalizedEvent("usage", usage=msg["usage"]))
    role = msg.get("role")
    content = msg.get("content")
    if role == "toolResult" or msg.get("isError") is not None and role == "toolResult":
        err = bool(msg.get("isError") or msg.get("is_error"))
        out.append(NormalizedEvent(
            "error" if err else "tool_result", text=_content_text(content),
            is_error=err,
            tool_call_id=str(msg["toolCallId"]) if msg.get("toolCallId") else None))
        return out
    if isinstance(content, list):
        for b in content:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text" and b.get("text"):
                out.append(NormalizedEvent("result" if final else "text",
                                           text=str(b["text"])))
            elif b.get("type") in ("toolCall", "tool_call", "tool_use"):
                out.append(NormalizedEvent(
                    "tool_call",
                    text=_s(b.get("arguments") or b.get("input") or b.get("args")),
                    tool_name=str(b.get("name") or b.get("tool_name") or "tool"),
                    tool_call_id=str(b["id"]) if b.get("id") else None))
    elif isinstance(content, str) and content:
        out.append(NormalizedEvent("result" if final else "text", text=content))
    return out


def _parse_pi(obj):
    out = []
    t = obj.get("type")
    if t == "session":
        sid = obj.get("id") or obj.get("session_id")
        if sid:
            out.append(NormalizedEvent("session", session_id=str(sid)))
        return out
    if t == "tool_execution_start":
        out.append(NormalizedEvent(
            "tool_call",
            text=_s(obj.get("args") or obj.get("input") or obj.get("parameters")),
            tool_name=str(obj.get("toolName") or obj.get("tool_name") or obj.get("name") or "tool"),
            tool_call_id=str(obj["toolCallId"]) if obj.get("toolCallId") else (
                str(obj["id"]) if obj.get("id") else None)))
        return out
    if t == "tool_execution_end":
        err = bool(obj.get("isError") or obj.get("is_error"))
        out.append(NormalizedEvent(
            "error" if err else "tool_result",
            text=_content_text(obj.get("result") or obj.get("output")),
            is_error=err,
            tool_call_id=str(obj["toolCallId"]) if obj.get("toolCallId") else None))
        return out
    if t == "tool_call":
        out.append(NormalizedEvent(
            "tool_call", text=_s(obj.get("arguments") or obj.get("input")),
            tool_name=str(obj.get("name") or obj.get("toolName") or "tool"),
            tool_call_id=str(obj["id"]) if obj.get("id") else None))
        return out
    if t == "tool_result":
        err = bool(obj.get("isError") or obj.get("is_error"))
        out.append(NormalizedEvent("error" if err else "tool_result",
                                   text=_content_text(obj.get("result") or obj.get("content")),
                                   is_error=err))
        return out
    if t == "message_end":
        return _pi_message_events(obj.get("message") if isinstance(obj.get("message"), dict) else {})
    if t in ("turn_end", "agent_end"):
        if isinstance(obj.get("message"), dict):
            out.extend(_pi_message_events(obj["message"], final=True))
        msgs = obj.get("messages")
        if isinstance(msgs, list):
            for m in reversed(msgs):
                if isinstance(m, dict) and m.get("role") == "assistant":
                    evs = _pi_message_events(m, final=True)
                    out.extend(e for e in evs if e.kind in ("text", "result"))
                    break
        if isinstance(obj.get("usage"), dict):
            out.append(NormalizedEvent("usage", usage=obj["usage"]))
        return out
    return out


def _parse_codex(obj):
    out = []
    sid = obj.get("thread_id") or obj.get("session_id")
    if not sid and isinstance(obj.get("thread"), dict):
        sid = obj["thread"].get("id")
    if sid:
        out.append(NormalizedEvent("session", session_id=str(sid)))
    t = obj.get("type")
    if t == "item.completed":
        item = obj.get("item") if isinstance(obj.get("item"), dict) else {}
        itype = item.get("type")
        if itype == "command_execution":
            cmd = item.get("command") or ""
            text = cmd if isinstance(cmd, str) else _s(cmd)
            out.append(NormalizedEvent(
                "tool_call", text=text, tool_name="command_execution",
                tool_call_id=str(item["id"]) if item.get("id") else None))
        elif itype == "agent_message":
            txt = item.get("text") or item.get("message") or ""
            if txt:
                out.append(NormalizedEvent("text", text=_s(txt)))
        elif itype == "file_change":
            changes = item.get("changes") or []
            names = []
            for c in changes if isinstance(changes, list) else []:
                if isinstance(c, dict) and c.get("path"):
                    names.append(str(c["path"]))
            out.append(NormalizedEvent(
                "tool_call", text=", ".join(names) or _s(changes),
                tool_name="file_change",
                tool_call_id=str(item["id"]) if item.get("id") else None))
        elif itype == "error":
            out.append(NormalizedEvent("error", text=err_text(item.get("message") or item),
                                       is_error=True))
    elif t == "turn.completed":
        if isinstance(obj.get("usage"), dict):
            out.append(NormalizedEvent("usage", usage=obj["usage"]))
    if obj.get("error") and t not in ("item.completed",):
        out.append(NormalizedEvent("error", text=err_text(obj["error"]), is_error=True))
    return out


def summarize_events(events):
    tool_calls = 0
    seen_calls = set()
    errors = 0
    seen_errors = set()
    usage = None
    session_id = None
    final_text = ""
    last_text = ""
    for e in events or []:
        if e.session_id:
            session_id = e.session_id
        if e.kind == "tool_call":
            if e.tool_call_id:
                if e.tool_call_id not in seen_calls:
                    seen_calls.add(e.tool_call_id)
                    tool_calls += 1
            else:
                tool_calls += 1
        elif e.kind == "error":
            key = e.tool_call_id or ("err:%d" % errors)
            if e.tool_call_id and e.tool_call_id in seen_errors:
                continue
            if e.tool_call_id:
                seen_errors.add(e.tool_call_id)
            errors += 1
        elif e.kind == "usage" and isinstance(e.usage, dict):
            if usage is None:
                usage = {}
            for k, v in e.usage.items():
                if isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    usage[k] = usage.get(k, 0) + v
                elif k not in usage:
                    usage[k] = v
        if e.kind == "result" and e.text:
            final_text = e.text
        elif e.kind == "text" and e.text:
            last_text = e.text
    if not final_text:
        final_text = last_text
    return {"tool_calls": tool_calls, "errors": errors, "usage": usage,
            "session_id": session_id, "final_text": final_text}


def snippet(text, limit=120):
    s = " ".join(str(text or "").split())
    return s[:limit] + ("..." if len(s) > limit else "")


def format_event(e) -> str | None:
    if e.kind == "tool_call":
        return f"tool {e.tool_name or 'tool'}: {snippet(e.text)}"
    if e.kind == "error":
        who = f" {e.tool_name}" if e.tool_name else ""
        return f"error{who}: {snippet(e.text)}"
    if e.kind in ("text", "result") and e.text:
        return f"assistant: {snippet(e.text)}"
    meta = e.meta if isinstance(e.meta, dict) else {}
    if e.kind == "run_start":
        return f"run start: {meta.get('name') or e.harness or ''}".rstrip()
    if e.kind == "turn_start":
        return "turn start"
    if e.kind == "turn_end":
        return "turn end"
    if e.kind == "heartbeat":
        return f"heartbeat: {meta.get('elapsed_s', 0)}s"
    if e.kind == "verify_start":
        return f"verify start: {meta.get('cmd') or ''}".rstrip()
    if e.kind == "verify_end":
        return f"verify end: rc={meta.get('rc')}"
    if e.kind == "run_end":
        return f"run end: {meta.get('state') or ''}".rstrip()
    if e.kind.startswith("steer_"):
        return f"steer {e.kind[6:]}: {snippet(e.text)}".rstrip()
    return None


def format_watch_line(e) -> str | None:
    return format_event(e)


class EventWriter:
    """Append-only writer for run-NN.events.jsonl (spec section D).

    One complete UTF-8 NDJSON line per event, flushed per write. Assigns
    ts/seq/round/harness when the event does not carry them yet.
    """

    def __init__(self, path, harness, rnd, append=False):
        self.path = Path(path)
        self.harness = harness
        self.round = int(rnd)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        if append and self.path.is_file():
            try:
                with open(self.path, "rb") as f:
                    self._seq = sum(1 for _ in f)
            except OSError:
                self._seq = 0
        self._f = open(self.path, "a" if append else "w", encoding="utf-8")
        self._closed = False

    def write_event(self, event, raw_offset=None) -> NormalizedEvent:
        if self._closed:  # reopen so a late lifecycle write never crashes
            self._f = open(self.path, "a", encoding="utf-8")
            self._closed = False
        if event.ts is None:
            event.ts = time.time()
        self._seq += 1
        event.seq = self._seq
        if event.round is None:
            event.round = self.round
        if not event.harness:
            event.harness = self.harness
        if raw_offset is not None:
            event.raw_offset = raw_offset
        line = json.dumps(event.to_jsonl_dict(), ensure_ascii=False)
        self._f.write(line + "\n")
        self._f.flush()
        return event

    def write_lifecycle(self, kind, text="", meta=None, is_error=False,
                        steer_id=None, session_id=None, usage=None,
                        tool_name=None, tool_call_id=None,
                        raw_offset=None) -> NormalizedEvent:
        return self.write_event(NormalizedEvent(
            kind, text=text, tool_name=tool_name, is_error=is_error,
            session_id=session_id, usage=usage, tool_call_id=tool_call_id,
            steer_id=steer_id, meta=meta), raw_offset=raw_offset)

    def write_heartbeat(self, elapsed_s, stdout_bytes, stderr_bytes,
                        raw_lines) -> NormalizedEvent:
        return self.write_lifecycle("heartbeat", meta={
            "elapsed_s": elapsed_s, "stdout_bytes": stdout_bytes,
            "stderr_bytes": stderr_bytes, "raw_lines": raw_lines})

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._f.flush()
            try:
                os.fsync(self._f.fileno())
            except OSError:
                pass
        except (OSError, ValueError):
            pass
        try:
            self._f.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def read_events_file(path, offset=0):
    """Incrementally read complete lines of an events.jsonl file.

    Returns (events, new_offset). Absent file -> ([], 0). An offset past
    EOF (rotated/truncated file) resets to 0. A trailing partial line is
    not consumed: new_offset stays at its start for the next call.
    Malformed complete lines are skipped but consumed.
    """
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
    complete = data.split(b"\n")[:-1]  # last piece is partial (or b"")
    consumed = sum(len(line) + 1 for line in complete)
    events = []
    for raw in complete:
        try:
            obj = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            continue
        if not isinstance(obj, dict) or not obj.get("kind"):
            continue
        events.append(NormalizedEvent.from_jsonl_dict(obj))
    return events, offset + consumed
