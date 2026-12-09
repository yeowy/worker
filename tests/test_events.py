"""JSONL parsing, summary aggregation, watch formatting for all harnesses.

Also WP1: EventWriter envelope/ordering, byte-offset tailing of
run-NN.events.jsonl, legacy raw-only fallback, and runner wiring.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from worker_cli import runner, state
from worker_cli.events import (
    EventWriter, format_event, parse_text, read_events_file, summarize_events,
)
from worker_cli.models import NormalizedEvent, RunMeta


def J(*objs):
    return "\n".join(json.dumps(o) for o in objs)


class ClaudeEventsTest(unittest.TestCase):
    TEXT = J(
        {"type": "system", "subtype": "init", "session_id": "claude-sess-1"},
        {"type": "assistant", "message": {"content": [
            {"type": "text", "text": "working on it"},
            {"type": "tool_use", "id": "t1", "name": "Bash",
             "input": {"command": "ls -la"}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1", "is_error": False,
             "content": "file.txt"}]}},
        {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t2", "name": "Read",
             "input": {"file_path": "x.py"}}]}},
        {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t2", "is_error": True,
             "content": "not found"}]}},
        {"type": "result", "session_id": "claude-sess-1", "is_error": False,
         "result": "all done folks",
         "usage": {"input_tokens": 100, "output_tokens": 50}},
    )

    def test_summary(self):
        s = summarize_events(parse_text("claude", self.TEXT))
        self.assertEqual(s["session_id"], "claude-sess-1")
        self.assertEqual(s["tool_calls"], 2)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["usage"]["input_tokens"], 100)
        self.assertEqual(s["usage"]["output_tokens"], 50)
        self.assertEqual(s["final_text"], "all done folks")

    def test_watch_lines(self):
        lines = [format_event(e) for e in parse_text("claude", self.TEXT)]
        lines = [l for l in lines if l]
        self.assertTrue(any("Bash" in l for l in lines))
        self.assertTrue(any(l.startswith("error") for l in lines))
        self.assertTrue(any("all done" in l for l in lines))


class AgyEventsTest(unittest.TestCase):
    TEXT = J(
        {"event": "init", "conversation_id": "agy-conv-1"},
        {"event": "step_update", "step_update": {
            "step_type": "tool", "state": "DONE",
            "tool_info": {"tool_name": "Bash",
                          "parameters": {"command": "ls"},
                          "output": "ok exited with code 0"}}},
        {"event": "step_update", "step_update": {
            "step_type": "tool", "state": "DONE",
            "tool_info": {"tool_name": "Bash",
                          "parameters": {"command": "bad"},
                          "output": "thing exited with code 2"}}},
        {"event": "step_update", "step_update": {
            "step_type": "agent_response", "state": "DONE",
            "text_delta": "agy finished here",
            "usage": {"input_tokens": 10, "output_tokens": 5}}},
    )

    def test_summary(self):
        s = summarize_events(parse_text("agy", self.TEXT))
        self.assertEqual(s["session_id"], "agy-conv-1")
        self.assertEqual(s["tool_calls"], 2)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["usage"]["output_tokens"], 5)
        self.assertEqual(s["final_text"], "agy finished here")


class MuseEventsTest(unittest.TestCase):
    TEXT = J(
        {"stream": {"id": "muse-sess-1"}, "record_type": "status"},
        {"record_type": "event", "event": {
            "type": "tool_call", "tool_name": "Bash",
            "arguments": {"command": "ls"}}},
        {"record_type": "event", "event": {
            "type": "tool_result", "tool_name": "Bash",
            "is_error": True, "text": "boom"}},
        {"record_type": "event", "event": {
            "type": "assistant_message", "text": "muse says hi"}},
        {"record_type": "event", "usage": {"input_tokens": 11, "output_tokens": 7}},
    )

    def test_summary(self):
        s = summarize_events(parse_text("muse", self.TEXT))
        self.assertEqual(s["session_id"], "muse-sess-1")
        self.assertEqual(s["tool_calls"], 1)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["usage"]["input_tokens"], 11)
        self.assertEqual(s["final_text"], "muse says hi")

    def test_watch_lines(self):
        lines = [format_event(e) for e in parse_text("muse", self.TEXT)]
        lines = [l for l in lines if l]
        self.assertTrue(any("Bash" in l for l in lines))
        self.assertTrue(any("muse says hi" in l for l in lines))


class PiEventsTest(unittest.TestCase):
    TEXT = J(
        {"type": "session", "id": "pi-sess-1"},
        {"type": "tool_execution_start", "toolCallId": "t1", "toolName": "Bash",
         "args": {"command": "ls"}},
        {"type": "tool_execution_end", "toolCallId": "t1", "isError": False,
         "result": "ok"},
        {"type": "message_end", "message": {"role": "assistant",
            "content": [{"type": "text", "text": "first reply"},
                        {"type": "toolCall", "id": "t1", "name": "Bash",
                         "arguments": {"command": "ls"}}],
            "usage": {"input": 20, "output": 10, "totalTokens": 30}}},
        {"type": "tool_execution_start", "toolCallId": "t2", "toolName": "Read",
         "args": {"path": "x"}},
        {"type": "tool_execution_end", "toolCallId": "t2", "isError": True,
         "result": "nope"},
        {"type": "agent_end", "messages": [
            {"role": "assistant",
             "content": [{"type": "text", "text": "pi final answer"}]}]},
    )

    def test_summary_dedupes_message_toolcall(self):
        s = summarize_events(parse_text("pi", self.TEXT))
        self.assertEqual(s["session_id"], "pi-sess-1")
        # t1 arrives via both execution_start and message_end toolCall.
        self.assertEqual(s["tool_calls"], 2)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["usage"]["totalTokens"], 30)
        self.assertEqual(s["final_text"], "pi final answer")

    def test_deepseek_alias_parses_same(self):
        s = summarize_events(parse_text("deepseek", self.TEXT))
        self.assertEqual(s["tool_calls"], 2)


class CodexEventsTest(unittest.TestCase):
    TEXT = J(
        {"type": "thread.started", "thread_id": "codex-thr-1"},
        {"type": "item.completed", "item": {
            "id": "i1", "type": "command_execution", "command": "ls -la"}},
        {"type": "item.completed", "item": {
            "id": "i2", "type": "agent_message", "text": "codex reporting"}},
        {"type": "item.completed", "item": {
            "id": "i3", "type": "file_change",
            "changes": [{"path": "a.py", "kind": "update"}]}},
        {"type": "turn.completed", "usage": {"input_tokens": 40, "output_tokens": 9}},
    )

    def test_summary(self):
        s = summarize_events(parse_text("codex", self.TEXT))
        self.assertEqual(s["session_id"], "codex-thr-1")
        self.assertEqual(s["tool_calls"], 2)
        self.assertEqual(s["errors"], 0)
        self.assertEqual(s["usage"]["input_tokens"], 40)
        self.assertEqual(s["final_text"], "codex reporting")


class CorruptLinesTest(unittest.TestCase):
    def test_corrupt_skipped_gracefully(self):
        text = "\n".join([
            "{not json at all",
            "",
            "[]",
            "123",
            '"just a string"',
            '{"type": "session", "id": "pi-ok-1"}',
            '{"broken": ',
        ])
        events = parse_text("pi", text)  # must not raise
        s = summarize_events(events)
        self.assertEqual(s["session_id"], "pi-ok-1")
        self.assertEqual(s["tool_calls"], 0)

    def test_empty_input(self):
        s = summarize_events(parse_text("claude", ""))
        self.assertEqual(s["tool_calls"], 0)
        self.assertIsNone(s["session_id"])
        self.assertEqual(s["final_text"], "")

    def test_watch_truncates_long_text(self):
        text = J({"type": "assistant", "message": {"content": [
            {"type": "text", "text": "word " * 100}]}})
        lines = [format_event(e) for e in parse_text("claude", text)]
        lines = [l for l in lines if l]
        self.assertEqual(len(lines), 1)
        self.assertLess(len(lines[0]), 200)
        self.assertTrue(lines[0].endswith("..."))


class EventWriterTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.path = Path(self._td.name) / "run-01.events.jsonl"

    def _lines(self):
        return [json.loads(l) for l in self.path.read_text().splitlines() if l]

    def test_envelope_and_ordering(self):
        w = EventWriter(self.path, "muse", 2)
        w.write_lifecycle("run_start", meta={"name": "r1"})
        w.write_event(NormalizedEvent("tool_call", text="ls",
                                      tool_name="Bash", tool_call_id="t1"))
        w.write_lifecycle("run_end", meta={"state": "ok"})
        w.close()
        lines = self._lines()
        self.assertEqual([l["kind"] for l in lines],
                         ["run_start", "tool_call", "run_end"])
        self.assertEqual([l["seq"] for l in lines], [1, 2, 3])
        for l in lines:
            self.assertEqual(l["v"], 1)
            self.assertIsInstance(l["ts"], float)
            self.assertEqual(l["round"], 2)
            self.assertEqual(l["harness"], "muse")
        self.assertEqual(lines[1]["tool"], "Bash")
        self.assertEqual(lines[1]["tool_call_id"], "t1")
        self.assertIsNone(lines[0]["tool"])
        self.assertEqual(lines[0]["meta"], {"name": "r1"})

    def test_heartbeat_shape(self):
        with EventWriter(self.path, "claude", 1) as w:
            w.write_heartbeat(12.5, 100, 3, 7)
        line = self._lines()[0]
        self.assertEqual(line["kind"], "heartbeat")
        self.assertEqual(line["meta"], {"elapsed_s": 12.5, "stdout_bytes": 100,
                                        "stderr_bytes": 3, "raw_lines": 7})

    def test_text_capped_at_16kib(self):
        with EventWriter(self.path, "claude", 1) as w:
            w.write_event(NormalizedEvent("text", text="x" * 20000))
        self.assertEqual(len(self._lines()[0]["text"]), 16384)

    def test_jsonl_roundtrip(self):
        ev = NormalizedEvent("steer_acked", text="hi", steer_id="abc12345",
                             ts=1.5, seq=4, round=3, harness="pi",
                             meta={"turn_id": "t9"}, raw_offset=99)
        back = NormalizedEvent.from_jsonl_dict(ev.to_jsonl_dict())
        self.assertEqual(back.kind, "steer_acked")
        self.assertEqual(back.steer_id, "abc12345")
        self.assertEqual(back.meta, {"turn_id": "t9"})
        self.assertEqual(back.raw_offset, 99)
        self.assertEqual(back.seq, 4)


class ReadEventsFileTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.path = Path(self._td.name) / "run-01.events.jsonl"
        with EventWriter(self.path, "codex", 1) as w:
            w.write_lifecycle("run_start", meta={"name": "x"})
            w.write_event(NormalizedEvent("text", text="hello"))

    def test_offset_tails_only_new(self):
        evs, off = read_events_file(self.path, 0)
        self.assertEqual(len(evs), 2)
        evs2, off2 = read_events_file(self.path, off)
        self.assertEqual(evs2, [])
        self.assertEqual(off2, off)
        with EventWriter(self.path, "codex", 1, append=True) as w:
            w.write_lifecycle("run_end", meta={"state": "ok"})
        evs3, _ = read_events_file(self.path, off)
        self.assertEqual([e.kind for e in evs3], ["run_end"])
        self.assertEqual(evs3[0].seq, 3)

    def test_absent_file(self):
        evs, off = read_events_file(Path(self._td.name) / "nope.jsonl", 5)
        self.assertEqual((evs, off), ([], 0))

    def test_rotated_offset_resets(self):
        evs, off = read_events_file(self.path, 10 ** 9)
        self.assertEqual(len(evs), 2)  # re-read from byte 0 after rotation
        self.assertLess(off, 10 ** 9)

    def test_partial_line_not_consumed(self):
        _, off = read_events_file(self.path, 0)
        with open(self.path, "a") as f:
            f.write('{"v":1,"kind":"run_end"')  # no LF yet
        evs, off2 = read_events_file(self.path, off)
        self.assertEqual(evs, [])
        self.assertEqual(off2, off)
        with open(self.path, "a") as f:
            f.write(',"meta":{}}\n')
        evs, _ = read_events_file(self.path, off)
        self.assertEqual([e.kind for e in evs], ["run_end"])

    def test_malformed_line_skipped_but_consumed(self):
        _, off = read_events_file(self.path, 0)
        with open(self.path, "a") as f:
            f.write("not json\n")
            f.write('{"kind":"run_end","seq":3}\n')
        evs, _ = read_events_file(self.path, off)
        self.assertEqual([e.kind for e in evs], ["run_end"])


class StateFallbackTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.base = Path(self._td.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        patcher = mock.patch.dict(os.environ,
                                  {"WORKER_STATE_DIR": str(self.base / "state")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.meta = RunMeta(name="legacy1", harness="claude",
                            workspace=str(self.ws))
        self.rd = state.ensure_run_dir("legacy1")
        state.save_meta(self.meta, self.rd)
        (self.rd / "run-01.jsonl").write_text(J(
            {"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": "t1", "name": "Bash",
                 "input": {"command": "ls"}}]}}) + "\n")

    def test_legacy_without_events_file_falls_back(self):
        evs = state.collect_normalized_events(self.meta)
        self.assertEqual([e.kind for e in evs], ["tool_call"])
        self.assertEqual(evs[0].tool_name, "Bash")
        self.assertEqual(evs[0].round, 1)
        self.assertEqual(evs[0].harness, "claude")
        self.assertEqual(evs[0].seq, 1)
        # Raw collection (summary/watch human path) is unchanged.
        self.assertEqual(len(state.collect_events(self.meta)), 1)

    def test_tail_events_incremental_on_raw(self):
        evs, offsets = state.tail_events(self.meta, {})
        self.assertEqual(len(evs), 1)
        evs, offsets = state.tail_events(self.meta, offsets)
        self.assertEqual(evs, [])
        with open(self.rd / "run-01.jsonl", "a") as f:
            f.write(J({"type": "assistant", "message": {"content": [
                {"type": "text", "text": "later"}]}}) + "\n")
        evs, offsets = state.tail_events(self.meta, offsets)
        self.assertEqual([e.kind for e in evs], ["text"])
        self.assertEqual(evs[0].seq, 2)

    def test_events_file_preferred_over_raw(self):
        with EventWriter(state.events_path_for(self.rd, 1), "claude", 1) as w:
            w.write_lifecycle("run_start", meta={"name": "legacy1"})
        evs = state.collect_normalized_events(self.meta)
        self.assertEqual([e.kind for e in evs], ["run_start"])
        # Raw-based summary must not double count via the events file.
        self.assertEqual(len(state.collect_events(self.meta)), 1)


FAKE_MUSE = r'''
import json, sys
from pathlib import Path
args = sys.argv[1:]
sid = args[args.index("--session-id") + 1]
print(json.dumps({"stream": {"id": sid}, "record_type": "status"}), flush=True)
print(json.dumps({"record_type": "event", "event": {
    "type": "tool_call", "tool_name": "Bash",
    "arguments": {"command": "ls"}}}), flush=True)
print(json.dumps({"record_type": "event", "event": {
    "type": "assistant_message", "text": "hello from fake muse"}}), flush=True)
'''


class RunnerEventsTest(unittest.TestCase):
    def test_execute_writes_normalized_stream(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "ws"
            ws.mkdir()
            fake = base / "fake_muse.py"
            fake.write_text("#!/usr/bin/env python3\n" + FAKE_MUSE)
            fake.chmod(0o755)
            env = {"WORKER_STATE_DIR": str(base / "state"),
                   "WORKER_BIN_MUSE": str(fake)}
            with mock.patch.dict(os.environ, env):
                meta = RunMeta(name="evt1", harness="muse", workspace=str(ws),
                               model="muse-ember-1.1-free", effort="low",
                               verify_cmd="true", round=1, state="running")
                done = runner.execute(meta, prompt="say hello", control={})
                self.assertEqual(done["state"], "ok")
                ep = base / "state" / "runs" / "evt1" / "run-01.events.jsonl"
                self.assertTrue(ep.is_file())
                lines = [json.loads(l) for l in ep.read_text().splitlines()]
                kinds = [l["kind"] for l in lines]
                self.assertEqual(kinds[0], "run_start")
                self.assertIn("turn_start", kinds)
                self.assertIn("tool_call", kinds)
                self.assertIn("turn_end", kinds)
                self.assertIn("verify_start", kinds)
                self.assertIn("verify_end", kinds)
                self.assertEqual(kinds[-1], "run_end")
                self.assertEqual([l["seq"] for l in lines],
                                 list(range(1, len(lines) + 1)))
                tool = next(l for l in lines if l["kind"] == "tool_call")
                self.assertEqual(tool["tool"], "Bash")
                self.assertIsInstance(tool["raw_offset"], int)
                run_start = lines[0]
                self.assertEqual(run_start["meta"]["effort"], "low")
                self.assertIn("say hello", run_start["meta"]["prompt_preview"])
                run_end = lines[-1]
                self.assertEqual(run_end["meta"]["state"], "ok")
                self.assertEqual(run_end["meta"]["verify_rc"], 0)
                # Summary still counts from raw exactly once (no double count).
                fresh = state.load_meta("evt1")
                self.assertEqual(state.build_summary(fresh).tool_calls, 1)
                # watch --json emits the normalized stream.
                from worker_cli.cli import main as cli_main
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(["watch", "evt1", "--json", "-n", "100"])
                self.assertEqual(rc, 0)
                wlines = [json.loads(l) for l in buf.getvalue().splitlines()]
                self.assertEqual(wlines[0]["kind"], "run_start")
                self.assertEqual(wlines[-1]["kind"], "run_end")
                # Human watch output is unchanged (raw-based, no lifecycle).
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(["watch", "evt1", "-n", "100"])
                self.assertEqual(rc, 0)
                self.assertIn("Bash", buf.getvalue())
                self.assertNotIn("run start", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
