"""WP2: lock-free steer inbox, steer/inbox CLI, capability flags."""
import io
import json
import os
import re
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from worker_cli import state, steer
from worker_cli.cli import main as cli_main
from worker_cli.models import RunMeta

PENDING_RE = re.compile(r"^\d{6}-[0-9a-f]{8}\.json$")


class SteerTestBase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.base = Path(self._td.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        self.state_dir = self.base / "state"
        patcher = mock.patch.dict(os.environ,
                                  {"WORKER_STATE_DIR": str(self.state_dir)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_run(self, name="run1", harness="muse", pid=None, **kw):
        meta = RunMeta(name=name, harness=harness, workspace=str(self.ws),
                       state=kw.pop("state", "running"),
                       pid=os.getpid() if pid is None else pid, **kw)
        state.ensure_run_dir(name)
        state.save_meta(meta)
        return meta

    def rd(self, name="run1"):
        return state.run_dir(name)

    def log_records(self, name="run1"):
        p = self.rd(name) / "steers.jsonl"
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    def pending_files(self, name="run1"):
        d = self.rd(name) / "inbox" / "pending"
        return sorted(d.glob("*.json")) if d.is_dir() else []

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()


class EnqueueTest(SteerTestBase):
    def test_writes_pending_and_log_line(self):
        self.make_run()
        msg = steer.enqueue_steer(self.rd(), "please stop and summarise",
                                  harness="muse", actor="alice", now=1000.0)
        self.assertEqual(msg.seq, 1)
        self.assertEqual(msg.status, "queued")
        self.assertEqual(msg.delivery_mode, "between_round")
        self.assertEqual(msg.pending_count, 1)
        self.assertEqual(msg.queued_at, 1000.0)
        self.assertEqual(msg.expires_at, 1000.0 + steer.DEFAULT_STEER_TTL)
        files = self.pending_files()
        self.assertEqual(len(files), 1)
        self.assertRegex(files[0].name, PENDING_RE)
        self.assertEqual(files[0].name, f"000001-{msg.id}.json")
        payload = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["text"], "please stop and summarise")
        records = self.log_records()
        self.assertEqual(len(records), 1)
        rec = records[0]
        self.assertEqual(rec["event"], "queued")
        self.assertEqual(rec["status"], "queued")
        self.assertEqual(rec["actor"], "alice")  # who
        self.assertEqual(rec["text"], "please stop and summarise")  # what
        self.assertEqual(rec["queued_at"], 1000.0)  # when
        self.assertEqual(rec["id"], msg.id)

    def test_seq_monotonic_and_ids_unique(self):
        self.make_run()
        a = steer.enqueue_steer(self.rd(), "one", harness="muse")
        b = steer.enqueue_steer(self.rd(), "two", harness="muse")
        self.assertEqual((a.seq, b.seq), (1, 2))
        self.assertNotEqual(a.id, b.id)
        self.assertEqual(b.pending_count, 2)

    def test_concurrent_appends_are_atomic(self):
        self.make_run()
        rd = self.rd()

        def send(i):
            return steer.enqueue_steer(rd, f"msg-{i}", harness="muse")

        with ThreadPoolExecutor(max_workers=8) as ex:
            msgs = list(ex.map(send, range(16)))
        self.assertEqual(sorted(m.seq for m in msgs), list(range(1, 17)))
        self.assertEqual(len({m.id for m in msgs}), 16)
        self.assertEqual(len(self.pending_files()), 16)
        records = self.log_records()
        self.assertEqual(len(records), 16)
        self.assertTrue(all(r["event"] == "queued" for r in records))
        listed = steer.list_steers(rd)
        self.assertEqual(len(listed), 16)
        self.assertEqual({x["text"] for x in listed},
                         {f"msg-{i}" for i in range(16)})

    def test_byte_cap(self):
        self.make_run()
        ok = steer.enqueue_steer(self.rd(), "a" * steer.MAX_STEER_BYTES,
                                 harness="muse")
        self.assertEqual(len(ok.text.encode()), steer.MAX_STEER_BYTES)
        with self.assertRaises(steer.SteerError) as ctx:
            steer.enqueue_steer(self.rd(), "a" * (steer.MAX_STEER_BYTES + 1),
                                harness="muse")
        self.assertEqual(ctx.exception.code, 2)

    def test_count_cap(self):
        self.make_run()
        for i in range(steer.MAX_QUEUED_STEERS):
            steer.enqueue_steer(self.rd(), f"m{i}", harness="muse")
        with self.assertRaises(steer.SteerError) as ctx:
            steer.enqueue_steer(self.rd(), "one too many", harness="muse")
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("queue full", str(ctx.exception))

    def test_empty_and_nul_messages(self):
        self.make_run()
        for bad in ("", "   ", "\x00\x00"):
            with self.subTest(bad=bad):
                with self.assertRaises(steer.SteerError) as ctx:
                    steer.enqueue_steer(self.rd(), bad, harness="muse")
                self.assertEqual(ctx.exception.code, 2)
        msg = steer.enqueue_steer(self.rd(), "a\x00b", harness="muse")
        self.assertEqual(msg.text, "ab")

    def test_ttl_validation_and_expiry_on_enqueue(self):
        self.make_run()
        for bad_ttl in (0, -5):
            with self.assertRaises(steer.SteerError):
                steer.enqueue_steer(self.rd(), "x", ttl=bad_ttl, harness="muse")
        first = steer.enqueue_steer(self.rd(), "first", ttl=10,
                                    harness="muse", now=1000.0)
        second = steer.enqueue_steer(self.rd(), "second", ttl=3600,
                                     harness="muse", now=2000.0)
        # First expired lazily: moved to done, recorded, frees the queue.
        self.assertEqual(len(self.pending_files()), 1)
        done = list((self.rd() / "inbox" / "done").glob("*.json"))
        self.assertEqual([p.name for p in done], [f"000001-{first.id}.json"])
        events = [r["event"] for r in self.log_records()]
        self.assertEqual(events, ["queued", "expired", "queued"])
        self.assertEqual(second.seq, 2)
        self.assertEqual(second.pending_count, 1)

    def test_ttl_expiry_in_listing_and_pop(self):
        self.make_run()
        steer.enqueue_steer(self.rd(), "stale", ttl=10, harness="muse",
                            now=1000.0)
        live = steer.enqueue_steer(self.rd(), "live", ttl=3600,
                                   harness="muse", now=1000.0)
        listed = steer.list_steers(self.rd(), now=2000.0)
        by_text = {x["text"]: x["status"] for x in listed}
        self.assertEqual(by_text["stale"], "expired")
        self.assertEqual(by_text["live"], "queued")
        counts = steer.summarize_steers(self.rd(), now=2000.0)
        self.assertEqual(counts["steers_pending"], 1)
        popped = steer.pop_pending_steers(self.rd(), now=1015.0)
        self.assertEqual([m.id for m in popped], [live.id])
        self.assertEqual(len(self.pending_files()), 0)


class TerminalAndModeTest(SteerTestBase):
    def test_terminal_done_refused_exit1(self):
        self.make_run()
        state.write_done(self.rd(), {"state": "ok", "agent_rc": 0,
                                     "verify_rc": 0, "round": 1})
        with self.assertRaises(steer.SteerTerminalError) as ctx:
            steer.enqueue_steer(self.rd(), "too late", harness="muse")
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("already finished (state=ok)", str(ctx.exception))
        self.assertIn("worker resume", str(ctx.exception))
        self.assertEqual(len(self.pending_files()), 0)

    def test_terminal_meta_state_refused(self):
        self.make_run(state="failed", pid=999999)
        with self.assertRaises(steer.SteerTerminalError):
            steer.enqueue_steer(self.rd(), "too late", harness="muse")

    def test_auto_mode_ladder(self):
        expect = {"deepseek": "mid_turn", "agy": "between_turn",
                  "muse": "between_round", "codex": "between_round",
                  "claude": "between_round"}
        for harness, delivery in expect.items():
            with self.subTest(harness=harness):
                name = f"auto-{harness}"
                self.make_run(name=name, harness=harness)
                msg = steer.enqueue_steer(self.rd(name), "hi", harness=harness)
                self.assertEqual(msg.delivery_mode, delivery)

    def test_explicit_mid_turn_refused_exit3(self):
        self.make_run()
        with self.assertRaises(steer.SteerUnsupportedError) as ctx:
            steer.enqueue_steer(self.rd(), "hi", mode="mid-turn",
                                harness="muse")
        self.assertEqual(ctx.exception.code, 3)
        self.assertEqual(len(self.pending_files()), 0)

    def test_explicit_modes_accepted(self):
        self.make_run(name="ds1", harness="deepseek")
        msg = steer.enqueue_steer(self.rd("ds1"), "hi", mode="mid-turn",
                                  harness="deepseek")
        self.assertEqual(msg.delivery_mode, "mid_turn")
        self.make_run(name="agy1", harness="agy")
        msg = steer.enqueue_steer(self.rd("agy1"), "hi", mode="mid-turn",
                                  harness="agy")
        self.assertEqual(msg.delivery_mode, "between_turn")
        self.make_run(name="mu1", harness="muse")
        msg = steer.enqueue_steer(self.rd("mu1"), "hi", mode="next-round",
                                  harness="muse")
        self.assertEqual(msg.delivery_mode, "between_round")

    def test_invalid_mode_exit2(self):
        self.make_run()
        with self.assertRaises(steer.SteerError) as ctx:
            steer.enqueue_steer(self.rd(), "hi", mode="whenever",
                                harness="muse")
        self.assertEqual(ctx.exception.code, 2)


class LifecycleTest(SteerTestBase):
    def test_record_status_delivered_moves_and_counts(self):
        self.make_run()
        msg = steer.enqueue_steer(self.rd(), "do it", harness="muse")
        found = steer.record_steer_status(self.rd(), msg.id, "delivered",
                                          detail="next round")
        self.assertTrue(found)
        self.assertEqual(len(self.pending_files()), 0)
        done = list((self.rd() / "inbox" / "done").glob("*.json"))
        self.assertEqual(len(done), 1)
        counts = steer.summarize_steers(self.rd())
        self.assertEqual(counts["steers_pending"], 0)
        self.assertEqual(counts["steers_delivered"], 1)
        history = steer.list_steers(self.rd(), include_done=True)
        self.assertEqual(history[0]["status"], "delivered")
        self.assertEqual(history[0]["detail"], "next round")
        events = [r["event"] for r in self.log_records()]
        self.assertEqual(events, ["queued", "delivered"])

    def test_record_nonterminal_status_keeps_pending(self):
        self.make_run()
        msg = steer.enqueue_steer(self.rd(), "do it", harness="deepseek")
        steer.record_steer_status(self.rd(), msg.id, "sent")
        self.assertEqual(len(self.pending_files()), 1)
        self.assertEqual(steer.list_steers(self.rd())[0]["status"], "sent")

    def test_cancel_pending(self):
        self.make_run()
        steer.enqueue_steer(self.rd(), "a", harness="muse")
        steer.enqueue_steer(self.rd(), "b", harness="muse")
        cleared = steer.cancel_pending(self.rd(), reason="inbox_clear")
        self.assertEqual(cleared, 2)
        self.assertEqual(len(self.pending_files()), 0)
        self.assertEqual(steer.cancel_pending(self.rd(), reason="x"), 0)
        history = steer.list_steers(self.rd(), include_done=True)
        self.assertEqual([h["status"] for h in history],
                         ["cancelled", "cancelled"])
        self.assertEqual(history[0]["detail"], "inbox_clear")

    def test_pop_returns_in_order_and_drains(self):
        self.make_run()
        a = steer.enqueue_steer(self.rd(), "a", harness="muse")
        b = steer.enqueue_steer(self.rd(), "b", harness="muse")
        popped = steer.pop_pending_steers(self.rd())
        self.assertEqual([m.id for m in popped], [a.id, b.id])
        self.assertEqual(steer.pop_pending_steers(self.rd()), [])

    def test_malformed_log_line_tolerated(self):
        self.make_run()
        steer.enqueue_steer(self.rd(), "a", harness="muse")
        with open(self.rd() / "steers.jsonl", "a", encoding="utf-8") as f:
            f.write('{"event": "queued", truncated')
        self.assertEqual(len(steer.list_steers(self.rd(), True)), 1)
        self.assertEqual(steer.summarize_steers(self.rd())["steers_pending"], 1)

    def test_list_and_summarize_create_no_dirs(self):
        self.make_run()
        self.assertEqual(steer.list_steers(self.rd()), [])
        self.assertEqual(steer.summarize_steers(self.rd())["total"], 0)
        self.assertFalse((self.rd() / "inbox").exists())
        self.assertFalse((self.rd() / "steers.jsonl").exists())


class SafetyTest(SteerTestBase):
    def test_shell_metacharacters_stored_verbatim(self):
        self.make_run()
        text = "$(touch pwned) `id`; rm -rf / ../../etc/passwd | cat > x \"q\""
        msg = steer.enqueue_steer(self.rd(), text, harness="muse")
        self.assertEqual(msg.text, text)
        self.assertFalse((self.base / "pwned").exists())
        payload = json.loads(self.pending_files()[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["text"], text)
        for p in self.pending_files():
            self.assertRegex(p.name, PENDING_RE)
            self.assertEqual(p.parent, self.rd() / "inbox" / "pending")

    def test_no_workspace_lock_created_or_touched(self):
        self.make_run()
        lock = state.lock_path_for_workspace(str(self.ws))
        self.assertFalse(lock.exists())
        msg = steer.enqueue_steer(self.rd(), "hello", harness="muse")
        steer.list_steers(self.rd())
        steer.record_steer_status(self.rd(), msg.id, "delivered")
        self.assertFalse(lock.exists())
        locks_root = state.locks_root()
        self.assertFalse(locks_root.exists() and any(locks_root.iterdir()))

    def test_existing_workspace_lock_untouched(self):
        self.make_run()
        lock = state.lock_path_for_workspace(str(self.ws))
        lock.parent.mkdir(parents=True, exist_ok=True)
        lock.write_text("12345 other-run\n", encoding="utf-8")
        before = lock.stat()
        steer.enqueue_steer(self.rd(), "hello", harness="muse")
        steer.cancel_pending(self.rd(), reason="test")
        after = lock.stat()
        self.assertEqual(lock.read_text(encoding="utf-8"), "12345 other-run\n")
        self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
        self.assertEqual(before.st_size, after.st_size)

    def test_notify_runner_guards(self):
        self.assertFalse(steer.notify_runner(None))
        self.assertFalse(steer.notify_runner(0))
        self.assertFalse(steer.notify_runner(-1))
        self.assertFalse(steer.notify_runner("not-a-pid"))
        self.assertFalse(steer.notify_runner(999999999))


class CliSteerTest(SteerTestBase):
    def test_steer_positional_text_and_json_shape(self):
        self.make_run()
        code, out, _err = self.run_cli(
            ["steer", "run1", "--json", "hello", "there"])
        self.assertEqual(code, 0)
        body = json.loads(out)
        self.assertEqual(body["name"], "run1")
        self.assertEqual(body["harness"], "muse")
        self.assertEqual(body["delivery_mode"], "between_round")
        self.assertEqual(body["status"], "queued")
        self.assertEqual(body["seq"], 1)
        self.assertRegex(body["id"], r"^[0-9a-f]{8}$")
        self.assertEqual(body["pending_count"], 1)
        self.assertIsInstance(body["queued_at"], float)
        payload = json.loads(self.pending_files()[0].read_text(encoding="utf-8"))
        self.assertEqual(payload["text"], "hello there")

    def test_steer_text_output(self):
        self.make_run()
        code, out, _err = self.run_cli(["steer", "run1", "hi"])
        self.assertEqual(code, 0)
        self.assertIn("queued steer #000001", out)
        self.assertIn("mode=between_round", out)
        self.assertIn("pending=1", out)

    def test_steer_from_file(self):
        self.make_run()
        prompt = self.base / "msg.txt"
        prompt.write_text("from a file\nsecond line\n", encoding="utf-8")
        code, _out, _err = self.run_cli(
            ["steer", "run1", "--json", "-f", str(prompt)])
        self.assertEqual(code, 0)
        payload = json.loads(self.pending_files()[0].read_text(encoding="utf-8"))
        self.assertIn("from a file", payload["text"])

    def test_steer_from_stdin_file_dash(self):
        self.make_run()
        with mock.patch("sys.stdin", io.StringIO("piped steer text")):
            code, _out, _err = self.run_cli(["steer", "run1", "-f", "-"])
        self.assertEqual(code, 0)
        self.assertEqual(steer.list_steers(self.rd())[0]["text"],
                         "piped steer text")

    def test_steer_positional_and_file_conflict_exit2(self):
        self.make_run()
        f = self.base / "m.txt"
        f.write_text("x", encoding="utf-8")
        code, _out, err = self.run_cli(["steer", "run1", "-f", str(f), "yo"])
        self.assertEqual(code, 2)

    def test_steer_unknown_run_exit1(self):
        code, _out, err = self.run_cli(["steer", "nope", "hi"])
        self.assertEqual(code, 1)
        self.assertIn("unknown run", err)

    def test_steer_terminal_exit1(self):
        self.make_run()
        state.write_done(self.rd(), {"state": "failed", "agent_rc": 1,
                                     "verify_rc": None, "round": 1})
        code, _out, err = self.run_cli(["steer", "run1", "hi"])
        self.assertEqual(code, 1)
        self.assertIn("already finished (state=failed)", err)
        self.assertIn("worker resume run1", err)

    def test_steer_mid_turn_on_between_round_exit3(self):
        self.make_run()
        code, _out, err = self.run_cli(
            ["steer", "run1", "--mode", "mid-turn", "hi"])
        self.assertEqual(code, 3)
        self.assertIn("does not support mid-turn", err)

    def test_steer_queue_full_exit2(self):
        self.make_run()
        for i in range(steer.MAX_QUEUED_STEERS):
            steer.enqueue_steer(self.rd(), f"m{i}", harness="muse")
        code, _out, err = self.run_cli(["steer", "run1", "overflow"])
        self.assertEqual(code, 2)
        self.assertIn("queue full", err)

    def test_steer_empty_exit2(self):
        self.make_run()
        code, _out, _err = self.run_cli(["steer", "run1", "   "])
        self.assertEqual(code, 2)

    def test_steer_path_traversal_name_exit2(self):
        self.make_run()
        for bad in ("../evil", "a/b", ".."):
            with self.subTest(bad=bad):
                code, _out, _err = self.run_cli(["steer", bad, "hi"])
                self.assertEqual(code, 2)
        self.assertFalse((self.base / "evil").exists())

    def test_inbox_listing_json_and_text(self):
        self.make_run()
        steer.enqueue_steer(self.rd(), "first steer", harness="muse")
        steer.enqueue_steer(self.rd(), "second steer", harness="muse")
        code, out, _err = self.run_cli(["inbox", "run1", "--json"])
        self.assertEqual(code, 0)
        body = json.loads(out)
        self.assertEqual(body["name"], "run1")
        self.assertEqual(body["pending_count"], 2)
        self.assertEqual(body["count"], 2)
        self.assertEqual([s["text"] for s in body["steers"]],
                         ["first steer", "second steer"])
        code, out, _err = self.run_cli(["inbox", "run1"])
        self.assertEqual(code, 0)
        self.assertIn("2 pending", out)
        self.assertIn("first steer", out)
        self.assertIn("#000001", out)

    def test_inbox_clear(self):
        self.make_run()
        steer.enqueue_steer(self.rd(), "a", harness="muse")
        steer.enqueue_steer(self.rd(), "b", harness="muse")
        code, out, _err = self.run_cli(["inbox", "run1", "--clear", "--json"])
        self.assertEqual(code, 0)
        body = json.loads(out)
        self.assertEqual(body["cleared"], 2)
        self.assertEqual(body["pending_count"], 0)
        self.assertEqual(len(self.pending_files()), 0)
        code, out, _err = self.run_cli(["inbox", "run1", "--all", "--json"])
        body = json.loads(out)
        self.assertEqual([s["status"] for s in body["steers"]],
                         ["cancelled", "cancelled"])
        code, out, _err = self.run_cli(["inbox", "run1", "--json"])
        self.assertEqual(json.loads(out)["count"], 0)

    def test_inbox_unknown_exit1_and_finished_ok(self):
        code, _out, _err = self.run_cli(["inbox", "nope"])
        self.assertEqual(code, 1)
        self.make_run()
        steer.enqueue_steer(self.rd(), "a", harness="muse")
        state.write_done(self.rd(), {"state": "ok", "agent_rc": 0,
                                     "verify_rc": 0, "round": 1})
        code, out, _err = self.run_cli(["inbox", "run1", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["pending_count"], 1)

    def test_inbox_empty_run(self):
        self.make_run()
        code, out, _err = self.run_cli(["inbox", "run1", "--json"])
        self.assertEqual(code, 0)
        body = json.loads(out)
        self.assertEqual(body["pending_count"], 0)
        self.assertEqual(body["steers"], [])


class SchemaAndFlagsTest(SteerTestBase):
    def test_new_meta_schema_version_2(self):
        meta = RunMeta(name="x", harness="muse")
        self.assertEqual(meta.schema_version, 2)
        self.assertIsNone(meta.steer_transport)
        d = meta.to_dict()
        self.assertEqual(d["schema_version"], 2)
        self.assertIn("steer_transport", d)

    def test_legacy_meta_defaults_to_version_1(self):
        legacy = {"name": "old1", "harness": "claude", "state": "ok",
                  "workspace": str(self.ws)}
        meta = RunMeta.from_dict(legacy)
        self.assertEqual(meta.schema_version, 1)
        self.assertIsNone(meta.steer_transport)
        rd = state.ensure_run_dir("old1")
        (rd / "meta.json").write_text(json.dumps(legacy), encoding="utf-8")
        loaded = state.load_meta("old1")
        self.assertEqual(loaded.schema_version, 1)
        summary = state.build_summary(loaded)
        self.assertEqual(summary.steers_pending, 0)
        self.assertEqual(summary.steers_delivered, 0)

    def test_legacy_running_run_steers_between_round(self):
        legacy = {"name": "old2", "harness": "deepseek", "state": "running",
                  "pid": os.getpid(), "workspace": str(self.ws), "round": 1}
        rd = state.ensure_run_dir("old2")
        (rd / "meta.json").write_text(json.dumps(legacy), encoding="utf-8")
        msg = steer.enqueue_steer(rd, "hi", harness="deepseek")
        self.assertEqual(msg.delivery_mode, "between_round")
        with self.assertRaises(steer.SteerUnsupportedError):
            steer.enqueue_steer(rd, "hi", mode="mid-turn", harness="deepseek")

    def test_run_summary_counters_and_text_gating(self):
        self.make_run()
        before = state.build_summary(state.load_meta("run1"))
        self.assertEqual(before.to_dict()["steers_pending"], 0)
        self.assertNotIn("steers_pending", state.format_summary(before))
        msg = steer.enqueue_steer(self.rd(), "hi", harness="muse")
        after = state.build_summary(state.load_meta("run1"))
        self.assertEqual(after.steers_pending, 1)
        self.assertIn("steers_pending: 1", state.format_summary(after))
        steer.record_steer_status(self.rd(), msg.id, "delivered")
        done = state.build_summary(state.load_meta("run1"))
        self.assertEqual(done.steers_pending, 0)
        self.assertEqual(done.steers_delivered, 1)
        text = state.format_summary(done)
        self.assertIn("steers_delivered: 1", text)
        self.assertNotIn("steers_pending:", text)

    def test_ps_rows_steer_fields_text_unchanged(self):
        self.make_run()
        steer.enqueue_steer(self.rd(), "hi", harness="muse")
        rows = state.ps_rows()
        row = [r for r in rows if r["name"] == "run1"][0]
        self.assertEqual(row["pending_steers"], 1)
        self.assertEqual(row["steers_delivered"], 0)
        self.assertEqual(row["steer_capability"], "between_round")
        code, out, _err = self.run_cli(["ps"])
        self.assertEqual(code, 0)
        self.assertNotIn("STEER", out.splitlines()[0])
        code, out, _err = self.run_cli(["ps", "--json"])
        body = json.loads(out)
        self.assertEqual(body[0]["pending_steers"], 1)

    def test_harnesses_json_capability_flags(self):
        code, out, _err = self.run_cli(["harnesses", "--json"])
        self.assertEqual(code, 0)
        rows = {r["name"]: r for r in json.loads(out)}
        expect = {
            "claude": ("between_round", "next_round_resume", False, "rich"),
            "agy": ("between_turn", "agy_stream_json", False, "coarse"),
            "muse": ("between_round", "next_round_resume", False, "terse"),
            "deepseek": ("mid_turn", "pi_rpc", True, "rich"),
            "codex": ("between_round", "next_round_resume", False, "coarse"),
        }
        for name, flags in expect.items():
            with self.subTest(harness=name):
                row = rows[name]
                got = (row["steer_capability"], row["steer_transport"],
                       row["supports_steer_ack"], row["live_event_fidelity"])
                self.assertEqual(got, flags)

    def test_harnesses_text_output_unchanged_shape(self):
        code, out, _err = self.run_cli(["harnesses"])
        self.assertEqual(code, 0)
        for line in out.splitlines():
            self.assertIn("status=", line)
        self.assertNotIn("steer_capability", out)

    def test_state_inbox_paths(self):
        rd = self.rd("whatever")
        self.assertEqual(state.inbox_path_for(rd), rd / "inbox")
        self.assertEqual(state.steers_path_for(rd), rd / "steers.jsonl")


if __name__ == "__main__":
    unittest.main()


