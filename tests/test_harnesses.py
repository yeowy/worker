"""Command/env/effort/readonly/resume construction for all 5 harnesses."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from worker_cli.harnesses import AGY_OVERRIDE, WORKER_OVERRIDE, get_adapter
from worker_cli.models import ALL_EFFORTS


def has_pair(argv, flag, value):
    return any(argv[i] == flag and argv[i + 1] == value
               for i in range(len(argv) - 1))


class ClaudeTest(unittest.TestCase):
    def setUp(self):
        self.ad = get_adapter("claude")

    def test_default_rw(self):
        b = self.ad.build("hello prompt")
        self.assertTrue(b.argv[0].endswith("claude"))
        self.assertIn("-p", b.argv)
        self.assertTrue(has_pair(b.argv, "--output-format", "stream-json"))
        self.assertIn("--verbose", b.argv)
        self.assertIn("--dangerously-skip-permissions", b.argv)
        self.assertNotIn("--model", b.argv)
        self.assertNotIn("--effort", b.argv)
        self.assertEqual(b.prompt_via, "stdin")

    def test_custom_model(self):
        b = self.ad.build("x", model="sonnet-1")
        self.assertTrue(has_pair(b.argv, "--model", "sonnet-1"))

    def test_efforts(self):
        expect = {"minimal": "low", "low": "low", "medium": "medium",
                  "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max"}
        for eff, mapped in expect.items():
            with self.subTest(effort=eff):
                b = self.ad.build("x", effort=eff)
                self.assertTrue(has_pair(b.argv, "--effort", mapped), b.argv)
        b = self.ad.build("x", effort="none")
        self.assertNotIn("--effort", b.argv)

    def test_readonly(self):
        b = self.ad.build("x", readonly=True)
        self.assertTrue(has_pair(b.argv, "--permission-mode", "plan"))
        self.assertTrue(has_pair(b.argv, "--allowedTools", "Read,Glob,Grep"))
        self.assertNotIn("--dangerously-skip-permissions", b.argv)

    def test_resume(self):
        b = self.ad.build("x", resume_session_id="sess-9")
        self.assertTrue(has_pair(b.argv, "--resume", "sess-9"))

    def test_worker_override(self):
        b = self.ad.build("hello prompt")
        self.assertEqual(b.prompt_via, "stdin")
        self.assertEqual(b.prompt_prefix, WORKER_OVERRIDE)
        self.assertTrue(b.prompt_prefix.startswith("USER OVERRIDE:"))
        self.assertIn("Do NOT call worker, ds, or spawn subagents.",
                      b.prompt_prefix)
        self.assertIn(" Do NOT read or write global agent memory (loom) "
                      "unless the brief explicitly asks.", b.prompt_prefix)
        # Prompt itself is not in argv for stdin delivery.
        self.assertNotIn("hello prompt", b.argv)


class AgyTest(unittest.TestCase):
    def setUp(self):
        self.ad = get_adapter("agy")

    def test_default_model_and_override(self):
        b = self.ad.build("do the thing")
        self.assertTrue(has_pair(b.argv, "--model", "gemini-4-neon"))
        self.assertIs(AGY_OVERRIDE, WORKER_OVERRIDE)
        self.assertTrue(b.argv[2].startswith(WORKER_OVERRIDE), b.argv[2])
        self.assertTrue(b.argv[2].startswith(AGY_OVERRIDE), b.argv[2])
        self.assertIn("do the thing", b.argv[2])
        self.assertIn("--dangerously-skip-permissions", b.argv)

    def test_efforts(self):
        expect = {"none": "none", "minimal": "low", "low": "low",
                  "medium": "medium", "high": "high", "xhigh": "xhigh",
                  "max": "max", "ultra": "max"}
        for eff, mapped in expect.items():
            with self.subTest(effort=eff):
                b = self.ad.build("x", effort=eff)
                self.assertTrue(has_pair(b.argv, "--effort", mapped), b.argv)

    def test_readonly_and_resume(self):
        b = self.ad.build("x", readonly=True, resume_session_id="conv-3")
        self.assertTrue(has_pair(b.argv, "--mode", "plan"))
        self.assertNotIn("--dangerously-skip-permissions", b.argv)
        self.assertTrue(has_pair(b.argv, "--resume", "conv-3"))
        # Override prefix is always present, even on resume.
        self.assertTrue(b.argv[2].startswith(WORKER_OVERRIDE))


class MuseTest(unittest.TestCase):
    def setUp(self):
        self.ad = get_adapter("muse")

    def test_default_rw(self):
        b = self.ad.build("hello", cwd="/tmp/ws", run_dir="/tmp/run1")
        self.assertEqual(b.argv[1], "exec")
        self.assertIn("--json", b.argv)
        self.assertTrue(has_pair(b.argv, "--model", "muse-ember-1.1-free"))
        self.assertTrue(has_pair(b.argv, "--reasoning-effort", "max"))
        self.assertIn("--yolo", b.argv)
        self.assertIn("--disable-request-user-input", b.argv)
        self.assertIn("--no-foreign-personal-context", b.argv)
        self.assertTrue(has_pair(b.argv, "--workspace", "/tmp/ws"))
        self.assertTrue(has_pair(b.argv, "--prompt-file", "/tmp/run1/prompt.txt"))
        self.assertEqual(b.prompt_via, "file")
        self.assertTrue(b.session_id and len(b.session_id) >= 32)
        self.assertTrue(has_pair(b.argv, "--session-id", b.session_id))

    def test_efforts_and_model(self):
        for eff in ALL_EFFORTS:
            with self.subTest(effort=eff):
                b = self.ad.build("x", model="m2", effort=eff, cwd=".")
                self.assertTrue(has_pair(b.argv, "--reasoning-effort", eff), b.argv)
                self.assertTrue(has_pair(b.argv, "--model", "m2"))

    def test_default_effort_max_and_explicit_override(self):
        self.assertEqual(self.ad.resolve_effort(None), "max")
        self.assertEqual(self.ad.map_effort(None), "max")
        b = self.ad.build("x", effort="low", cwd=".")
        self.assertTrue(has_pair(b.argv, "--reasoning-effort", "low"), b.argv)
        self.assertEqual(self.ad.resolve_effort("high"), "high")

    def test_readonly(self):
        b = self.ad.build("x", readonly=True, cwd=".")
        self.assertNotIn("--yolo", b.argv)
        for flag in ("--trust-workspace", "--disable-approval", "--disable-write",
                     "--disable-shell", "--no-foreign-personal-context"):
            self.assertIn(flag, b.argv)

    def test_resume_reuses_session(self):
        b = self.ad.build("x", cwd=".", resume_session_id="fixed-uuid-1")
        self.assertTrue(has_pair(b.argv, "--session-id", "fixed-uuid-1"))
        self.assertEqual(b.session_id, "fixed-uuid-1")


class DeepSeekTest(unittest.TestCase):
    def setUp(self):
        self.ad = get_adapter("deepseek")

    def test_pi_alias(self):
        self.assertIs(get_adapter("pi"), self.ad)
        self.assertEqual(self.ad.name, "deepseek")

    def test_default(self):
        b = self.ad.build("hello", run_dir="/tmp/r1")
        self.assertIn("--no-mcp", b.argv)
        self.assertTrue(has_pair(b.argv, "--mode", "json"))
        self.assertTrue(has_pair(b.argv, "--provider", "opencode-go"))
        self.assertTrue(has_pair(b.argv, "--model", "deepseek-v4.1-flash"))
        self.assertTrue(has_pair(b.argv, "--session-dir", "/tmp/r1/pi-sessions"))
        self.assertTrue(b.argv[-1].startswith(WORKER_OVERRIDE), b.argv[-1])
        self.assertIn("hello", b.argv[-1])
        self.assertNotIn("--thinking", b.argv)

    def test_worker_override_via_pi_alias(self):
        b = get_adapter("pi").build("hello pi", run_dir="/tmp/r2")
        self.assertIn("--no-mcp", b.argv)
        self.assertIn(" Do NOT read or write global agent memory (loom) "
                      "unless the brief explicitly asks.", b.argv[-1])
        self.assertTrue(b.argv[-1].startswith(WORKER_OVERRIDE), b.argv[-1])
        self.assertTrue(b.argv[-1].endswith("hello pi"), b.argv[-1])

    def test_provider_model_split(self):
        b = self.ad.build("x", model="opencode/deepseek-v4.1-flash-free")
        self.assertTrue(has_pair(b.argv, "--provider", "opencode"))
        self.assertTrue(has_pair(b.argv, "--model", "deepseek-v4.1-flash-free"))
        self.assertEqual(b.provider, "opencode")
        self.assertEqual(b.model, "deepseek-v4.1-flash-free")

    def test_explicit_provider_wins_over_split(self):
        b = self.ad.build("x", model="opencode/deepseek-v4.1-flash-free",
                          provider="myprov")
        self.assertTrue(has_pair(b.argv, "--provider", "myprov"))
        self.assertTrue(has_pair(b.argv, "--model", "opencode/deepseek-v4.1-flash-free"))

    def test_efforts(self):
        expect = {"none": "off", "minimal": "minimal", "low": "low",
                  "medium": "medium", "high": "high", "xhigh": "xhigh",
                  "max": "max", "ultra": "max"}
        for eff, mapped in expect.items():
            with self.subTest(effort=eff):
                b = self.ad.build("x", effort=eff)
                self.assertTrue(has_pair(b.argv, "--thinking", mapped), b.argv)

    def test_readonly_and_resume(self):
        b = self.ad.build("x", readonly=True)
        self.assertIn("--no-mcp", b.argv)
        self.assertTrue(has_pair(b.argv, "--tools", "read,grep,find,ls"))
        b2 = self.ad.build("x", run_dir="/tmp/r9", resume_session_id="sess-42")
        self.assertIn("--no-mcp", b2.argv)
        self.assertTrue(has_pair(b2.argv, "--session", "sess-42"))
        self.assertNotIn("--session-dir", b2.argv)

    def test_api_key_from_env(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY")}
        env["OPENCODE_GO_API_KEY"] = "sk-from-env"
        with mock.patch.dict(os.environ, env, clear=True):
            b = self.ad.build("x")
            self.assertEqual(b.env.get("OPENCODE_API_KEY"), "sk-from-env")

    def test_api_key_from_file(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / ".config" / "opencode-go"
            cfg.mkdir(parents=True)
            (cfg / "api_key").write_text("  sk-from-file\n")
            env = {k: v for k, v in os.environ.items()
                   if k not in ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY")}
            env["HOME"] = td
            with mock.patch.dict(os.environ, env, clear=True):
                b = self.ad.build("x")
                self.assertEqual(b.env.get("OPENCODE_API_KEY"), "sk-from-file")

    def test_api_key_not_overridden_when_present(self):
        with mock.patch.dict(os.environ, {"OPENCODE_API_KEY": "already"}):
            b = self.ad.build("x")
            self.assertNotIn("OPENCODE_API_KEY", b.env)


class CodexTest(unittest.TestCase):
    def setUp(self):
        self.ad = get_adapter("codex")

    def test_default_rw(self):
        b = self.ad.build("hello", cwd="/tmp/ws")
        self.assertEqual(b.argv[1], "exec")
        self.assertIn("--json", b.argv)
        self.assertIn("--approve-for-me", b.argv)
        self.assertTrue(has_pair(b.argv, "-C", "/tmp/ws"))
        self.assertEqual(b.argv[-1], "-")
        self.assertEqual(b.prompt_via, "stdin")
        self.assertNotIn("-m", b.argv)
        self.assertNotIn("-c", b.argv)

    def test_model_and_efforts(self):
        expect = {"minimal": "minimal", "low": "low", "medium": "medium",
                  "high": "high", "xhigh": "xhigh", "max": "max", "ultra": "max"}
        for eff, mapped in expect.items():
            with self.subTest(effort=eff):
                b = self.ad.build("x", model="gpt-x", effort=eff, cwd=".")
                self.assertTrue(has_pair(b.argv, "-m", "gpt-x"))
                self.assertTrue(
                    has_pair(b.argv, "-c", f'model_reasoning_effort="{mapped}"'), b.argv)
        b = self.ad.build("x", effort="none", cwd=".")
        self.assertNotIn("-c", b.argv)

    def test_readonly(self):
        b = self.ad.build("x", readonly=True, cwd=".")
        self.assertTrue(has_pair(b.argv, "-s", "read-only"))
        self.assertNotIn("--approve-for-me", b.argv)

    def test_resume(self):
        b = self.ad.build("x", cwd=".", resume_session_id="thr-7")
        self.assertEqual(b.argv[1:4], ["exec", "resume", "thr-7"])
        self.assertIn("--approve-for-me", b.argv)
        self.assertEqual(b.argv[-1], "-")


class ClaudeRunnerStdinOverrideTest(unittest.TestCase):
    def test_runner_prepends_worker_override_to_stdin(self):
        from worker_cli.models import RunMeta
        from worker_cli.runner import execute

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "ws"
            ws.mkdir()
            capture = base / "stdin.txt"
            fake = base / "fake-claude"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import os, sys\n"
                "data = sys.stdin.read()\n"
                "open(os.environ['FAKE_CAPTURE'], 'w').write(data)\n"
                "print('{\"type\": \"system\", \"subtype\": \"init\", "
                "\"session_id\": \"s1\"}', flush=True)\n",
                encoding="utf-8")
            fake.chmod(0o755)
            env = {
                "WORKER_STATE_DIR": str(base / "state"),
                "WORKER_BIN_CLAUDE": str(fake),
                "FAKE_CAPTURE": str(capture),
            }
            meta = RunMeta(name="ovr1", harness="claude",
                           workspace=str(ws), round=1)
            with mock.patch.dict(os.environ, env):
                done = execute(meta, prompt="do the thing")
            self.assertEqual(done["state"], "ok", done)
            sent = capture.read_text(encoding="utf-8")
            self.assertTrue(sent.startswith(WORKER_OVERRIDE), sent)
            self.assertTrue(sent.endswith("do the thing"), sent)


class CliDefaultsTest(unittest.TestCase):
    def test_run_and_start_default_to_muse(self):
        from worker_cli.cli import build_parser
        for argv in (["run", "hi"], ["start", "nm", "hi"]):
            with self.subTest(argv=argv):
                args = build_parser().parse_args(argv)
                self.assertEqual(args.harness, "muse")
                self.assertIsNone(args.effort)
                self.assertIsNone(args.model)

    def test_explicit_overrides_parse(self):
        from worker_cli.cli import build_parser
        args = build_parser().parse_args(
            ["run", "-H", "claude", "-m", "sonnet-1", "-e", "high", "hi"])
        self.assertEqual((args.harness, args.model, args.effort),
                         ("claude", "sonnet-1", "high"))

    def test_non_muse_adapters_have_no_default_effort(self):
        for name in ("claude", "agy", "deepseek", "codex"):
            with self.subTest(harness=name):
                self.assertIsNone(get_adapter(name).resolve_effort(None))


class BinaryOverrideTest(unittest.TestCase):
    def test_env_override_wins(self):
        with mock.patch.dict(os.environ, {"WORKER_BIN_CLAUDE": "/tmp/fake-claude"}):
            b = get_adapter("claude").build("x")
            self.assertEqual(b.argv[0], "/tmp/fake-claude")
        with mock.patch.dict(os.environ, {"WORKER_BIN_PI": "/tmp/fake-pi"}):
            b = get_adapter("deepseek").build("x")
            self.assertEqual(b.argv[0], "/tmp/fake-pi")


if __name__ == "__main__":
    unittest.main()
