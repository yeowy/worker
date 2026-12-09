"""JSONL parsing, summary aggregation, watch formatting for all harnesses."""
import json
import unittest

from worker_cli.events import format_event, parse_text, summarize_events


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


if __name__ == "__main__":
    unittest.main()
