"""End-to-end lifecycle via a fake harness CLI injected through WORKER_BIN_*."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / "worker"

FAKE_CLI = r'''
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]

def emit(obj):
    print(json.dumps(obj), flush=True)

def val_after(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

sleep = os.environ.get("FAKE_SLEEP") == "1"
try:
    sleep_secs = float(os.environ.get("FAKE_SLEEP_SECS") or 60)
except ValueError:
    sleep_secs = 60.0
prompt = ""

if "--prompt-file" in args:  # muse
    sid = val_after("--session-id", "muse-fake-sess")
    prompt = Path(val_after("--prompt-file")).read_text()
    emit({"stream": {"id": sid}, "record_type": "status"})
    emit({"record_type": "event", "event": {"type": "tool_call",
          "tool_name": "Bash", "arguments": {"command": "ls"}}})
    emit({"record_type": "event", "event": {
        "type": "assistant_message", "text": "hello from fake muse"}})
    emit({"record_type": "event",
          "usage": {"input_tokens": 11, "output_tokens": 7}})
elif "--mode" in args:  # pi / deepseek
    prompt = args[-1] if args else ""
    sid = "pi-fake-sess"
    emit({"type": "session", "id": sid})
    emit({"type": "tool_execution_start", "toolCallId": "t1",
          "toolName": "Bash", "args": {"command": "ls"}})
    emit({"type": "tool_execution_end", "toolCallId": "t1",
          "isError": False, "result": "ok"})
    emit({"type": "message_end", "message": {"role": "assistant",
          "content": [{"type": "text", "text": "hello from fake pi"}],
          "usage": {"input": 3, "output": 4, "totalTokens": 7}}})
elif "--verbose" in args:  # claude (prompt on stdin)
    prompt = sys.stdin.read()
    sid = "claude-fake-sess"
    emit({"type": "system", "subtype": "init", "session_id": sid})
    emit({"type": "assistant", "message": {"content": [
        {"type": "text", "text": "hello from fake claude"},
        {"type": "tool_use", "id": "t1", "name": "Bash",
         "input": {"command": "ls"}}]}})
    emit({"type": "result", "session_id": sid, "is_error": False,
          "result": "hello from fake claude",
          "usage": {"input_tokens": 5, "output_tokens": 6}})
elif args and args[0] == "exec":  # codex (prompt on stdin)
    prompt = sys.stdin.read()
    emit({"type": "thread.started", "thread_id": "codex-fake-thr"})
    emit({"type": "item.completed", "item": {
        "id": "i1", "type": "command_execution", "command": "ls"}})
    emit({"type": "item.completed", "item": {
        "id": "i2", "type": "agent_message", "text": "hello from fake codex"}})
    emit({"type": "turn.completed",
          "usage": {"input_tokens": 8, "output_tokens": 2}})
elif args and args[0] == "-p":  # agy (prompt after -p)
    prompt = args[1] if len(args) > 1 else ""
    emit({"event": "init", "conversation_id": "agy-fake-conv"})
    emit({"event": "step_update", "step_update": {
        "step_type": "tool", "state": "DONE",
        "tool_info": {"tool_name": "Bash",
                      "parameters": {"command": "ls"}, "output": "ok"}}})
    emit({"event": "step_update", "step_update": {
        "step_type": "agent_response", "state": "DONE",
        "text_delta": "hello from fake agy"}})
else:
    prompt = " ".join(args)

if sleep or "sleep" in prompt.lower():
    time.sleep(sleep_secs)
sys.exit(0)
'''


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True,
                   capture_output=True, text=True)


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = Path(self._td.name)
        self.ws = base / "ws"
        self.ws.mkdir()
        _git(self.ws, "init", "-b", "main")
        _git(self.ws, "config", "user.email", "t@example.com")
        _git(self.ws, "config", "user.name", "Tester")
        (self.ws / "README.md").write_text("hi\n")
        _git(self.ws, "add", "-A")
        _git(self.ws, "commit", "-m", "init")
        self.fake = base / "fake_cli.py"
        self.fake.write_text("#!/usr/bin/env python3\n" + FAKE_CLI)
        self.fake.chmod(0o755)
        self.state_dir = base / "state"
        self._counter = 0

    def env_for(self, extra_env=None):
        env = dict(os.environ)
        env.update({
            "WORKER_STATE_DIR": str(self.state_dir),
            "WORKER_BIN_MUSE": str(self.fake),
            "WORKER_BIN_CLAUDE": str(self.fake),
            "WORKER_BIN_PI": str(self.fake),
            "WORKER_BIN_AGY": str(self.fake),
            "WORKER_BIN_CODEX": str(self.fake),
        })
        env.pop("FAKE_SLEEP", None)
        env.pop("FAKE_SLEEP_SECS", None)
        if extra_env:
            env.update(extra_env)
        return env

    def cli(self, *args, extra_env=None, timeout=60):
        return subprocess.run([str(BIN), *args], cwd=str(self.ws),
                              env=self.env_for(extra_env),
                              capture_output=True, text=True, timeout=timeout)

    def summary_json(self, name):
        r = self.cli("summary", name, "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def wait_running(self, name, timeout_s=10):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            r = self.cli("ps")
            for line in r.stdout.splitlines():
                if line.split()[:1] == [name] and "running" in line:
                    return True
            time.sleep(0.2)
        return False

    def cleanup_run(self, name):
        try:
            self.cli("stop", name, timeout=15)
        except Exception:
            pass

    def test_foreground_verify_pass(self):
        r = self.cli("run", "-H", "muse", "--name", "vpass",
                     "-v", "true", "say hello")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s = self.summary_json("vpass")
        self.assertEqual(s["state"], "ok")
        self.assertGreaterEqual(s["tool_calls"], 1)
        self.assertIn("hello from fake muse", s["final_text"])
        self.assertEqual(s["verify_rc"], 0)
        human = self.cli("summary", "vpass")
        self.assertIn("PASS", human.stdout)

    def test_run_defaults_to_muse_max(self):
        r = self.cli("run", "--name", "defrun", "say hello")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s = self.summary_json("defrun")
        self.assertEqual(s["harness"], "muse")
        self.assertEqual(s["model"], "muse-ember-1.1-free")
        self.assertEqual(s["effort"], "max")
        self.assertIn("hello from fake muse", s["final_text"])

    def test_start_defaults_to_muse_max(self):
        r = self.cli("start", "defstart", "hello detached")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        w = self.cli("wait", "defstart", "--poll", "0.2")
        self.assertEqual(w.returncode, 0, w.stderr + w.stdout)
        s = self.summary_json("defstart")
        self.assertEqual(s["harness"], "muse")
        self.assertEqual(s["model"], "muse-ember-1.1-free")
        self.assertEqual(s["effort"], "max")

    def test_explicit_overrides_still_work(self):
        r = self.cli("run", "-H", "muse", "-m", "custom-model", "-e", "low",
                     "--name", "defexp", "say hello")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s = self.summary_json("defexp")
        self.assertEqual(s["harness"], "muse")
        self.assertEqual(s["model"], "custom-model")
        self.assertEqual(s["effort"], "low")

    def test_non_muse_without_effort_keeps_none(self):
        r = self.cli("run", "-H", "claude", "--name", "defclaude", "say hello")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s = self.summary_json("defclaude")
        self.assertEqual(s["harness"], "claude")
        self.assertIsNone(s["effort"])

    def test_foreground_verify_fail(self):
        r = self.cli("run", "-H", "claude", "--name", "vfail",
                     "-v", "false", "say hello")
        self.assertNotEqual(r.returncode, 0)
        s = self.summary_json("vfail")
        self.assertEqual(s["state"], "verify-fail")
        self.assertNotEqual(s["verify_rc"], 0)
        self.assertEqual(s["session_id"], "claude-fake-sess")

    def test_detached_start_ps_wait_watch(self):
        r = self.cli("start", "det1", "-H", "muse", "hello detached")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertIn("detached", r.stdout)
        self.assertIn("name=det1", r.stdout)
        self.assertTrue((self.ws / ".ds-worktrees" / "det1").is_dir())
        w = self.cli("wait", "det1", "--poll", "0.2")
        self.assertEqual(w.returncode, 0, w.stderr + w.stdout)
        ps = self.cli("ps", "--json")
        rows = json.loads(ps.stdout)
        self.assertTrue(any(row["name"] == "det1" for row in rows))
        watch = self.cli("watch", "det1")
        self.assertEqual(watch.returncode, 0, watch.stderr)
        self.assertIn("Bash", watch.stdout)
        self.assertIn("hello from fake muse", watch.stdout)
        logs = self.cli("logs", "det1")
        self.assertIn("tool_call", logs.stdout)

    def test_resume_runs_second_round(self):
        r = self.cli("run", "-H", "muse", "--name", "res1", "first hello")
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        s1 = self.summary_json("res1")
        self.assertTrue(s1["session_id"])
        r2 = self.cli("resume", "res1", "second hello")
        self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
        s2 = self.summary_json("res1")
        self.assertEqual(s2["session_id"], s1["session_id"])
        self.assertEqual(s2["round"], 2)
        run2 = self.state_dir / "runs" / "res1" / "run-02.jsonl"
        self.assertTrue(run2.is_file())
        self.assertIn(s1["session_id"], run2.read_text())

    def test_stop_sleeping_detached(self):
        r = self.cli("run", "-d", "-H", "muse", "--name", "sleepy",
                     "do not sleep yet", extra_env={"FAKE_SLEEP": "1"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "sleepy")
        self.assertTrue(self.wait_running("sleepy"), "run never showed running")
        t0 = time.time()
        s = self.cli("stop", "sleepy")
        elapsed = time.time() - t0
        self.assertEqual(s.returncode, 0, s.stderr + s.stdout)
        self.assertLess(elapsed, 5)
        summ = self.summary_json("sleepy")
        self.assertEqual(summ["state"], "stopped")

    def test_timeout_kills_long_worker(self):
        t0 = time.time()
        r = self.cli("run", "-H", "muse", "--name", "slow1", "-t", "1",
                     "sleep please", timeout=30)
        elapsed = time.time() - t0
        self.assertNotEqual(r.returncode, 0)
        self.assertLess(elapsed, 20)
        s = self.summary_json("slow1")
        self.assertEqual(s["state"], "timeout")

    def test_flock_rejects_second_writer_allows_readonly(self):
        r = self.cli("run", "-d", "-H", "muse", "--name", "lock1",
                     "hold the lock", extra_env={"FAKE_SLEEP": "1"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "lock1")
        self.assertTrue(self.wait_running("lock1"), "first run never started")
        r2 = self.cli("run", "-H", "muse", "--name", "lock2", "second writer")
        self.assertNotEqual(r2.returncode, 0, r2.stdout)
        self.assertIn("lock", (r2.stderr + r2.stdout).lower())
        r3 = self.cli("run", "-H", "muse", "--name", "lockro",
                      "--readonly", "just reading")
        self.assertEqual(r3.returncode, 0, r3.stderr + r3.stdout)
        self.assertEqual(self.summary_json("lockro")["state"], "ok")
        stop = self.cli("stop", "lock1")
        self.assertEqual(stop.returncode, 0, stop.stderr + stop.stdout)


    # --- WP3: between-round steer drain ---------------------------------
    def rd_of(self, name):
        return self.state_dir / "runs" / name

    def steer_ok(self, name, text):
        r = self.cli("steer", name, text)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        return r

    def steer_log(self, name):
        p = self.rd_of(name) / "steers.jsonl"
        if not p.is_file():
            return []
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

    def events_of(self, name, rnd):
        p = self.rd_of(name) / f"run-{rnd:02d}.events.jsonl"
        if not p.is_file():
            return []
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

    def test_wp3_drain_multiple_steers_in_order_before_verify(self):
        r = self.cli("run", "-d", "-H", "muse", "--name", "drain1",
                     "-v", "true", "please sleep now",
                     extra_env={"FAKE_SLEEP_SECS": "4"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "drain1")
        self.assertTrue(self.wait_running("drain1"))
        self.steer_ok("drain1", "first steer text")
        self.steer_ok("drain1", "second steer text")
        w = self.cli("wait", "drain1", "--poll", "0.2")
        self.assertEqual(w.returncode, 0, w.stderr + w.stdout)
        s = self.summary_json("drain1")
        self.assertEqual(s["state"], "ok")
        self.assertEqual(s["round"], 2)
        self.assertEqual(s["steers_delivered"], 2)
        self.assertEqual(s["steers_pending"], 0)
        self.assertEqual(s["verify_rc"], 0)  # verify ran after round 2
        rd = self.rd_of("drain1")
        self.assertEqual((rd / "prompt-02.txt").read_text(),
                         "first steer text\n\nsecond steer text")
        self.assertTrue((rd / "run-02.jsonl").is_file())
        self.assertFalse((rd / "run-03.jsonl").exists())
        self.assertTrue((rd / "verify.log").is_file())
        delivered = [x for x in self.steer_log("drain1")
                     if x["event"] == "delivered"]
        self.assertEqual([x["seq"] for x in delivered], [1, 2])
        self.assertEqual([x["round"] for x in delivered], [2, 2])
        ev1 = [e for e in self.events_of("drain1", 1)
               if e["kind"] == "steer_queued"]
        self.assertEqual(len(ev1), 2)
        ev2 = [e for e in self.events_of("drain1", 2)
               if e["kind"] == "steer_consumed"]
        self.assertEqual([e["steer_id"] for e in ev2],
                         [x["id"] for x in delivered])
        ps = json.loads(self.cli("ps", "--json").stdout)
        row = [x for x in ps if x["name"] == "drain1"][0]
        self.assertEqual(row["pending_steers"], 0)
        self.assertEqual(row["steers_delivered"], 2)

    def test_wp3_foreground_run_drains_steer(self):
        proc = subprocess.Popen(
            [str(BIN), "run", "-H", "muse", "--name", "fg1",
             "please sleep now"],
            cwd=str(self.ws),
            env=self.env_for({"FAKE_SLEEP_SECS": "3"}),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.cleanup_run, "fg1")
        try:
            self.assertTrue(self.wait_running("fg1"))
            self.steer_ok("fg1", "foreground steer text")
            out, err = proc.communicate(timeout=30)
        except Exception:
            proc.kill()
            raise
        self.assertEqual(proc.returncode, 0, err + out)
        s = self.summary_json("fg1")
        self.assertEqual(s["state"], "ok")
        self.assertEqual(s["round"], 2)
        self.assertEqual(s["steers_delivered"], 1)
        self.assertEqual(
            (self.rd_of("fg1") / "prompt-02.txt").read_text(),
            "foreground steer text")

    @unittest.skipUnless(hasattr(signal, "SIGUSR1"), "no SIGUSR1")
    def test_wp3_wakeup_handler_sets_flag_without_killing(self):
        from worker_cli import runner as _runner

        control = {}
        old = _runner.install_wakeup_handler(control)
        if old is _runner._NO_WAKE:
            self.skipTest("SIGUSR1 handler unavailable")
        try:
            for _ in range(2):  # bad moments: repeated, mid-whatever
                control.pop("steer_wake", None)
                os.kill(os.getpid(), signal.SIGUSR1)
                deadline = time.time() + 2
                while not control.get("steer_wake") and time.time() < deadline:
                    time.sleep(0.01)
                self.assertTrue(control.get("steer_wake"))
        finally:
            signal.signal(signal.SIGUSR1, old or signal.SIG_DFL)
        # Signalling ourselves through the public guard stays a no-op.
        self.assertFalse(_runner.steer.notify_runner(os.getpid()))

    @unittest.skipUnless(hasattr(signal, "SIGUSR1"), "no SIGUSR1")
    def test_wp3_sigusr1_midround_safe_no_double_drain(self):
        r = self.cli("run", "-d", "-H", "muse", "--name", "sig1",
                     "please sleep now",
                     extra_env={"FAKE_SLEEP_SECS": "4"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "sig1")
        self.assertTrue(self.wait_running("sig1"))
        meta = json.loads((self.rd_of("sig1") / "meta.json").read_text())
        pid = meta["pid"]  # _exec supervisor pid
        self.assertTrue(pid)
        for _ in range(3):
            os.kill(pid, signal.SIGUSR1)
        self.assertEqual(self.summary_json("sig1")["state"], "running")
        self.steer_ok("sig1", "wake up and finish")
        os.kill(pid, signal.SIGUSR1)
        w = self.cli("wait", "sig1", "--poll", "0.2")
        self.assertEqual(w.returncode, 0, w.stderr + w.stdout)
        s = self.summary_json("sig1")
        self.assertEqual(s["state"], "ok")
        self.assertEqual(s["round"], 2)
        self.assertEqual(s["steers_delivered"], 1)
        self.assertFalse((self.rd_of("sig1") / "prompt-03.txt").exists())
        delivered = [x for x in self.steer_log("sig1")
                     if x["event"] == "delivered"]
        self.assertEqual(len(delivered), 1)

    def test_wp3_stop_cancels_pending_steers(self):
        r = self.cli("run", "-d", "-H", "muse", "--name", "stop1",
                     "please sleep now",
                     extra_env={"FAKE_SLEEP_SECS": "60"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "stop1")
        self.assertTrue(self.wait_running("stop1"))
        self.steer_ok("stop1", "never delivered one")
        self.steer_ok("stop1", "never delivered two")
        t0 = time.time()
        s = self.cli("stop", "stop1")
        self.assertLess(time.time() - t0, 5)
        self.assertEqual(s.returncode, 0, s.stderr + s.stdout)
        summ = self.summary_json("stop1")
        self.assertEqual(summ["state"], "stopped")
        self.assertEqual(summ["steers_pending"], 0)
        self.assertEqual(summ["steers_delivered"], 0)
        cancelled = [x for x in self.steer_log("stop1")
                     if x["event"] == "cancelled"]
        self.assertEqual(len(cancelled), 2)
        self.assertTrue(all(x["detail"] == "run_stopped" for x in cancelled))
        pending = self.rd_of("stop1") / "inbox" / "pending"
        self.assertEqual(list(pending.glob("*.json")), [])
        ev = [e for e in self.events_of("stop1", 1)
              if e["kind"] == "steer_cancelled"]
        self.assertEqual(len(ev), 2)
        done = json.loads((self.rd_of("stop1") / "done.json").read_text())
        self.assertEqual(done["steers_cancelled"], 2)

    def test_wp3_timeout_spans_steered_rounds(self):
        t0 = time.time()
        r = self.cli("run", "-d", "-H", "muse", "--name", "tspan",
                     "-t", "3", "please sleep now",
                     extra_env={"FAKE_SLEEP_SECS": "2"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "tspan")
        self.assertTrue(self.wait_running("tspan"))
        # Round 2's prompt also sleeps; a per-round timeout reset would
        # let it finish ok, the global budget must kill it instead.
        self.steer_ok("tspan", "sleep again in round two")
        w = self.cli("wait", "tspan", "--poll", "0.2")
        elapsed = time.time() - t0
        self.assertNotEqual(w.returncode, 0, w.stderr + w.stdout)
        self.assertLess(elapsed, 8)
        s = self.summary_json("tspan")
        self.assertEqual(s["state"], "timeout")
        self.assertEqual(s["round"], 2)
        self.assertEqual(s["steers_delivered"], 1)
        self.assertTrue((self.rd_of("tspan") / "prompt-02.txt").is_file())

    def test_wp3_mid_turn_harness_stays_queued(self):
        r = self.cli("run", "-d", "-H", "deepseek", "--name", "mid1",
                     "please sleep now",
                     extra_env={"FAKE_SLEEP_SECS": "2"})
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.addCleanup(self.cleanup_run, "mid1")
        self.assertTrue(self.wait_running("mid1"))
        sr = self.steer_ok("mid1", "mid turn please")
        self.assertIn("mode=mid_turn", sr.stdout)
        w = self.cli("wait", "mid1", "--poll", "0.2")
        self.assertEqual(w.returncode, 0, w.stderr + w.stdout)
        s = self.summary_json("mid1")
        self.assertEqual(s["state"], "ok")
        self.assertEqual(s["round"], 1)  # no extra round was spawned
        self.assertEqual(s["steers_pending"], 1)
        self.assertEqual(s["steers_delivered"], 0)
        self.assertIn("mid_turn", s["steer_note"])
        rd = self.rd_of("mid1")
        self.assertFalse((rd / "prompt-02.txt").exists())
        pending = rd / "inbox" / "pending"
        self.assertEqual(len(list(pending.glob("*.json"))), 1)
        delivered = [x for x in self.steer_log("mid1")
                     if x["event"] == "delivered"]
        self.assertEqual(delivered, [])

    def test_wp3_auto_round_cap_leaves_steers_queued(self):
        from unittest import mock

        cap_fake = self.state_dir.parent / "cap_fake.py"
        cap_fake.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "prompt_file = args[args.index('--prompt-file') + 1]\n"
            "sid = args[args.index('--session-id') + 1]\n"
            "prompt = Path(prompt_file).read_text()\n"
            "print(json.dumps({'stream': {'id': sid},"
            " 'record_type': 'status'}), flush=True)\n"
            "print(json.dumps({'record_type': 'event', 'event':"
            " {'type': 'assistant_message', 'text': 'cap round'}}), flush=True)\n"
            "if 'enqueue-next' in prompt:\n"
            f"    sys.path.insert(0, {str(ROOT)!r})\n"
            "    from worker_cli.steer import enqueue_steer\n"
            "    enqueue_steer(Path(prompt_file).parent,"
            " 'again enqueue-next', harness='muse')\n")
        cap_fake.chmod(0o755)
        from worker_cli import runner as _runner
        from worker_cli.models import RunMeta

        meta = RunMeta(name="cap1", harness="muse",
                       workspace=str(self.ws), state="pending", round=1)
        env = {"WORKER_STATE_DIR": str(self.state_dir),
               "WORKER_BIN_MUSE": str(cap_fake),
               "PYTHONPATH": str(ROOT)}
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(_runner, "MAX_AUTO_ROUNDS", 2):
            done = _runner.execute(meta, prompt="enqueue-next please")
        self.assertEqual(done["state"], "ok")
        self.assertEqual(done["round"], 3)
        self.assertEqual(done["auto_rounds"], 2)
        self.assertEqual(done["steers_pending"], 1)
        self.assertIn("cap", done["steer_note"])
        rd = self.rd_of("cap1")
        self.assertTrue((rd / "prompt-03.txt").is_file())
        self.assertFalse((rd / "prompt-04.txt").exists())
        delivered = [x for x in self.steer_log("cap1")
                     if x["event"] == "delivered"]
        self.assertEqual([x["round"] for x in delivered], [2, 3])
        pending = rd / "inbox" / "pending"
        self.assertEqual(len(list(pending.glob("*.json"))), 1)
        s = self.summary_json("cap1")
        self.assertEqual(s["steers_delivered"], 2)
        self.assertEqual(s["steers_pending"], 1)
        self.assertIn("cap", s["steer_note"])


if __name__ == "__main__":
    unittest.main()
