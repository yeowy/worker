"""WP5 Muse MSP transport: echo-provider wire tests + runner/auto-fallback.

Live tests drive the real ``muse serve --provider echo`` (no API spend)
under a temporary XDG_DATA_HOME so no session logs touch the real home.
"""
import json
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from worker_cli import state, steer
from worker_cli.events import parse_line
from worker_cli.harnesses import get_adapter, muse_msp_enabled
from worker_cli.models import RunMeta
from worker_cli.transports import MuseMspTransport, msp_line_to_events


def has_pair(argv, flag, value):
    return any(argv[i] == flag and argv[i + 1] == value
               for i in range(len(argv) - 1))


class MspMapperTest(unittest.TestCase):
    def test_tool_started_and_completed(self):
        started = msp_line_to_events({"method": "item/started", "params": {
            "item": {"kind": "toolCall", "tool": "Bash", "callId": "c1",
                     "args": "{\"command\": \"ls\"}", "status": "inProgress"}}})
        self.assertEqual([(e.kind, e.tool_name, e.tool_call_id) for e in started],
                         [("tool_call", "Bash", "c1")])
        done = msp_line_to_events({"method": "item/completed", "params": {
            "item": {"kind": "toolCall", "tool": "Bash", "callId": "c1",
                     "status": "completed", "visibleOutput": "ok"}}})
        self.assertEqual([(e.kind, e.text, e.is_error) for e in done],
                         [("tool_result", "ok", False)])

    def test_tool_completed_error(self):
        done = msp_line_to_events({"method": "item/completed", "params": {
            "item": {"kind": "toolCall", "tool": "Bash", "callId": "c2",
                     "status": "failed", "exitCode": 3,
                     "visibleOutput": "boom"}}})
        self.assertEqual(done[0].kind, "error")
        self.assertTrue(done[0].is_error)

    def test_agent_message_delta_and_completed(self):
        delta = msp_line_to_events({"method": "item/delta", "params": {
            "itemId": "i1", "field": "text", "delta": "hel"}})
        self.assertEqual([(e.kind, e.text) for e in delta], [("text", "hel")])
        done = msp_line_to_events({"method": "item/completed", "params": {
            "item": {"kind": "agentMessage", "itemId": "i1",
                     "text": "hello", "status": "completed"}}})
        self.assertEqual([(e.kind, e.text) for e in done], [("text", "hello")])

    def test_turn_completed_usage_and_lifecycle(self):
        evs = msp_line_to_events({"method": "turn/completed", "params": {
            "turnId": "t1", "terminal": "completed", "durationMs": 29,
            "usage": {"inputTokens": 3, "outputTokens": 2}}})
        kinds = [e.kind for e in evs]
        self.assertEqual(kinds, ["usage", "turn_end"])
        self.assertEqual(evs[0].usage, {"inputTokens": 3, "outputTokens": 2})
        self.assertEqual(evs[1].meta["turn_id"], "t1")
        self.assertFalse(evs[1].is_error)

    def test_unknown_and_user_items_ignored(self):
        self.assertEqual(msp_line_to_events(
            {"method": "session/statusChanged", "params": {}}), [])
        self.assertEqual(msp_line_to_events(
            {"method": "item/completed", "params": {
                "item": {"kind": "userMessage", "text": "hi"}}}), [])
        self.assertEqual(msp_line_to_events({"id": 9, "result": {}}), [])

    def test_raw_parser_uses_mapper(self):
        evs = parse_line("muse", json.dumps({
            "method": "item/completed", "params": {
                "item": {"kind": "agentMessage", "text": "hello"}}}))
        self.assertEqual([(e.kind, e.text) for e in evs], [("text", "hello")])


class MuseStreamingAdapterTest(unittest.TestCase):
    def setUp(self):
        self.ad = get_adapter("muse")

    def test_default_is_exec_between_round(self):
        env = {k: v for k, v in os.environ.items() if k != "WORKER_MUSE_MSP"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(muse_msp_enabled())
            b = self.ad.build("hi", cwd="/tmp", run_dir="/tmp/r")
            self.assertEqual(b.argv[1], "exec")
            self.assertEqual(b.transport, "next_round_resume")
            self.assertEqual(self.ad.effective_steer_capability(), "between_round")
            self.assertEqual(self.ad.effective_steer_transport(), "next_round_resume")
            self.assertFalse(self.ad.effective_supports_steer_ack())
            self.assertEqual(self.ad.effective_live_event_fidelity(), "terse")

    def test_explicit_stream_mode_serve_echo(self):
        b = self.ad.build("hi", cwd="/tmp", provider="echo", stream_mode=True)
        self.assertEqual(b.argv[1], "serve")
        self.assertTrue(has_pair(b.argv, "--provider", "echo"))
        self.assertNotIn("--model", b.argv)  # echo takes no model id
        self.assertIn("--disable-request-user-input", b.argv)
        self.assertIn("--disable-sandbox", b.argv)
        self.assertNotIn("--no-session-log", b.argv)  # durable for resume
        self.assertEqual(b.transport, "msp_stdio")
        self.assertEqual(b.approval_mode, "allowAll")
        self.assertEqual(b.prompt_via, "msp")
        self.assertEqual(b.session_id.count("-"), 4)
        self.assertEqual(b.session_id[14], "7")  # UUIDv7 (serve rejects v4)
        self.assertEqual(self.ad.effective_steer_capability(stream_mode=True),
                         "mid_turn")
        self.assertEqual(self.ad.effective_steer_transport(stream_mode=True),
                         "msp_stdio")
        self.assertTrue(self.ad.effective_supports_steer_ack(stream_mode=True))
        self.assertEqual(self.ad.effective_live_event_fidelity(stream_mode=True),
                         "rich")

    def test_env_switch_enables_streaming(self):
        with mock.patch.dict(os.environ, {"WORKER_MUSE_MSP": "1"}):
            self.assertTrue(muse_msp_enabled())
            b = self.ad.build("hi", cwd="/tmp", provider="echo")
            self.assertEqual(b.argv[1], "serve")
            self.assertEqual(self.ad.effective_steer_capability(), "mid_turn")

    def test_readonly_serve_fails_closed(self):
        b = self.ad.build("hi", cwd="/tmp", readonly=True, provider="echo",
                          stream_mode=True)
        self.assertIn("--disable-write", b.argv)
        self.assertIn("--disable-shell", b.argv)
        self.assertNotIn("--disable-sandbox", b.argv)
        self.assertEqual(b.approval_mode, "denyUnmatched")


def _muse_available():
    return bool(get_adapter("muse").found_binary())


@unittest.skipUnless(_muse_available(), "muse binary not found")
class MuseMspEchoTransportTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.base = Path(self._td.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        env = dict(os.environ)
        env["XDG_DATA_HOME"] = str(self.base / "xdg")
        env["HOME"] = str(self.base / "home")
        self.env = env

    def tearDown(self):
        self._td.cleanup()

    def _transport(self, objs, extra=("--no-session-log",)):
        ad = get_adapter("muse")
        built = ad.build("say hello", cwd=str(self.ws), provider="echo",
                         stream_mode=True)
        t = MuseMspTransport(
            built.argv, env=self.env, cwd=str(self.ws), extra_args=extra,
            on_line=lambda raw, obj: objs.append(obj))
        return t, built

    def test_handshake_turn_steer_and_clean_shutdown(self):
        objs = []
        t, built = self._transport(objs)
        t.start()
        try:
            init = t.initialize()
            self.assertIn("museHome", init)
            t.start_session(str(self.ws), session_id=built.session_id,
                            approval_mode=built.approval_mode)
            self.assertEqual(t.session_id, built.session_id)
            turn_id = t.start_turn("say hello")
            self.assertTrue(turn_id)
            rid = t.steer_turn("also say bye")
            ack = None
            deadline = time.time() + 20
            while time.time() < deadline and not (
                    ack is not None and t.turn_completed):
                for o in t.poll(0.2):
                    if o.get("id") == rid:
                        ack = o
                if ack is None:
                    ack = t.response_for(rid)
            self.assertIsNotNone(ack, "no steer ack seen")
            self.assertEqual(ack["result"]["status"], "accepted")
            self.assertTrue(t.turn_completed)
            events = [e for o in objs for e in msp_line_to_events(o)]
            self.assertTrue(any(e.kind == "text" and "echo: say hello" in e.text
                                for e in events), events)
            self.assertTrue(any(e.kind == "session" for e in events))
        finally:
            started = time.time()
            rc = t.shutdown(timeout=5)
            elapsed = time.time() - started
        self.assertEqual(rc, 0)
        self.assertLess(elapsed, 10)
        self.assertIsNotNone(t.proc.poll())

    def test_clean_shutdown_on_stdin_eof_without_turn(self):
        objs = []
        t, built = self._transport(objs)
        t.start()
        t.initialize()
        t.start_session(str(self.ws), session_id=built.session_id,
                        approval_mode=built.approval_mode)
        started = time.time()
        rc = t.shutdown(timeout=5)  # closes stdin; serve exits 0 on EOF
        self.assertEqual(rc, 0)
        self.assertLess(time.time() - started, 10)
        self.assertEqual(t.shutdown(timeout=5), 0)  # idempotent

    def test_resume_session_across_processes(self):
        objs = []
        t, built = self._transport(objs, extra=())  # durable sessions
        t.start()
        try:
            t.initialize()
            t.start_session(str(self.ws), session_id=built.session_id,
                            approval_mode=built.approval_mode)
            t.start_turn("say hello")
            deadline = time.time() + 20
            while time.time() < deadline and not t.turn_completed:
                t.poll(0.2)
            self.assertTrue(t.turn_completed)
            sid = t.session_id
        finally:
            self.assertEqual(t.shutdown(timeout=5), 0)
        objs2 = []
        t2, _built2 = self._transport(objs2, extra=())
        t2.start()
        try:
            t2.initialize()
            t2.start_session(str(self.ws), resume_session_id=sid,
                             approval_mode="allowAll")
            self.assertEqual(t2.session_id, sid)
        finally:
            self.assertEqual(t2.shutdown(timeout=5), 0)


@unittest.skipUnless(_muse_available(), "muse binary not found")
class MuseMspRunnerTest(unittest.TestCase):
    def test_streaming_round_steer_acked_and_resume(self):
        from worker_cli.events import read_events_file
        from worker_cli.runner import execute

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "ws"
            ws.mkdir()
            env = {
                "WORKER_STATE_DIR": str(base / "state"),
                "XDG_DATA_HOME": str(base / "xdg"),
                "HOME": str(base / "home"),
                "WORKER_MUSE_MSP": "1",
            }
            meta = RunMeta(
                name="msp1", harness="muse", provider="echo", effort="low",
                workspace=str(ws), round=1, timeout=120,
                steer_transport="msp_stdio")
            with mock.patch.dict(os.environ, env):
                rd = state.ensure_run_dir("msp1")
                state.save_meta(meta, rd)
                msg = steer.enqueue_steer(rd, "also say bye", harness="muse")
                self.assertEqual(msg.delivery_mode, "mid_turn")
                done = execute(meta, prompt="say hello")
                self.assertEqual(done["state"], "ok", done)
                self.assertTrue(meta.session_id)
                sid1 = meta.session_id
                # Raw tee keeps the unchanged run-NN.jsonl format.
                raw = (rd / "run-01.jsonl").read_text(encoding="utf-8")
                self.assertIn('"method":"turn/completed"', raw)
                self.assertIn("echo: say hello", raw)
                # Normalized stream: live text + steer lifecycle + ack.
                evs, _ = read_events_file(rd / "run-01.events.jsonl", 0)
                kinds = [e.kind for e in evs]
                self.assertIn("steer_acked", kinds)
                self.assertTrue(any(
                    e.kind == "text" and "echo: say hello" in e.text
                    for e in evs), kinds)
                ack_ev = [e for e in evs if e.kind == "steer_acked"][0]
                self.assertEqual(ack_ev.steer_id, msg.id)
                # steers.jsonl records the ack; nothing left pending.
                records = [json.loads(x) for x in
                           (rd / "steers.jsonl").read_text().splitlines() if x]
                self.assertIn("acked", [r.get("status") for r in records])
                counts = steer.summarize_steers(rd)
                self.assertEqual(counts["steers_pending"], 0)
                self.assertEqual(counts["steers_delivered"], 1)
                summary = state.build_summary(state.load_meta("msp1"))
                self.assertEqual(summary.steers_delivered, 1)
                self.assertEqual(summary.session_id, sid1)
                # Resume (round 2) reattaches to the recorded session.
                meta2 = state.load_meta("msp1")
                meta2.round = 2
                state.save_meta(meta2, rd)
                done2 = execute(meta2, prompt="say hello again")
                self.assertEqual(done2["state"], "ok", done2)
                self.assertEqual(meta2.session_id, sid1)
                self.assertTrue((rd / "run-02.events.jsonl").is_file())


class MuseExecFallbackTest(unittest.TestCase):
    def test_streaming_off_still_exec_and_steer_drains_next_round(self):
        from worker_cli.runner import execute

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "ws"
            ws.mkdir()
            fake = base / "fake-muse"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "args = sys.argv[1:]\n"
                "assert args and args[0] == 'exec', args\n"
                "sid = args[args.index('--session-id') + 1]\n"
                "print(json.dumps({'stream': {'id': sid}, "
                "'record_type': 'status'}), flush=True)\n"
                "print(json.dumps({'record_type': 'event', 'event': "
                "{'type': 'assistant_message', 'text': 'fake done'}}), "
                "flush=True)\n",
                encoding="utf-8")
            fake.chmod(0o755)
            env = {k: v for k, v in os.environ.items()
                   if k not in ("WORKER_MUSE_MSP",)}
            env.update({
                "WORKER_STATE_DIR": str(base / "state"),
                "WORKER_BIN_MUSE": str(fake),
            })
            meta = RunMeta(name="fb1", harness="muse", workspace=str(ws),
                           round=1, timeout=60,
                           steer_transport="next_round_resume")
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertFalse(muse_msp_enabled())
                rd = state.ensure_run_dir("fb1")
                state.save_meta(meta, rd)
                steer.enqueue_steer(rd, "do the next thing", harness="muse")
                done = execute(meta, prompt="do it")
            self.assertEqual(done["state"], "ok", done)
            self.assertEqual(done["round"], 2)  # drained between rounds
            self.assertTrue((rd / "run-02.jsonl").is_file())
            counts = steer.summarize_steers(rd)
            self.assertEqual(counts["steers_delivered"], 1)
            self.assertEqual(counts["steers_pending"], 0)


if __name__ == "__main__":
    unittest.main()
