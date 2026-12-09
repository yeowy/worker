"""End-to-end lifecycle via a fake harness CLI injected through WORKER_BIN_*."""
import json
import os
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
    time.sleep(60)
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

    def cli(self, *args, extra_env=None, timeout=60):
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
        if extra_env:
            env.update(extra_env)
        return subprocess.run([str(BIN), *args], cwd=str(self.ws), env=env,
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


if __name__ == "__main__":
    unittest.main()
