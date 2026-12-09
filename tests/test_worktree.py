"""Real temp git repo: create/land/drop worktrees and dependency symlinks."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from worker_cli.worktree import create_worktree, drop_worktree, land_worktree


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, (args, r.stderr)
    return r.stdout.strip()


class WorktreeTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.repo = Path(self._td.name) / "repo"
        self.repo.mkdir()
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.email", "t@example.com")
        git(self.repo, "config", "user.name", "Tester")
        (self.repo / "a.txt").write_text("line one\nline two\n")
        # Deps live in the main tree but are not tracked (like real repos).
        (self.repo / ".gitignore").write_text(".env\nnode_modules/\n")
        # node_modules with entries that must be skipped + nested deps.
        nm = self.repo / "node_modules"
        (nm / "pkg-a").mkdir(parents=True)
        (nm / "pkg-a" / "index.js").write_text("module.exports = 1;\n")
        (nm / ".vite").mkdir()
        (nm / ".cache").mkdir()
        (nm / ".pnpm-task-run-state-1").write_text("state")
        (nm / "file.txt").write_text("hi")
        sub_nm = self.repo / "sub" / "node_modules" / "dep"
        sub_nm.mkdir(parents=True)
        (sub_nm / "x.js").write_text("x")
        (self.repo / ".env").write_text("SECRET=1\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-m", "init")

    def test_create_and_link_deps(self):
        wt = create_worktree(self.repo, "feat")
        self.assertEqual(wt, self.repo / ".ds-worktrees" / "feat")
        self.assertTrue((wt / "a.txt").is_file())
        self.assertEqual(git(wt, "branch", "--show-current"), "ds/feat")
        # .env symlinked into the worktree.
        self.assertTrue((wt / ".env").is_symlink())
        self.assertEqual((wt / ".env").read_text(), "SECRET=1\n")
        # Top-level node_modules: real dir with per-entry symlinks.
        wnm = wt / "node_modules"
        self.assertTrue(wnm.is_dir() and not wnm.is_symlink())
        self.assertTrue((wnm / "pkg-a").is_symlink())
        self.assertEqual((wnm / "pkg-a" / "index.js").read_text(),
                         "module.exports = 1;\n")
        self.assertTrue((wnm / "file.txt").is_symlink())
        for skipped in (".vite", ".cache", ".pnpm-task-run-state-1"):
            self.assertFalse((wnm / skipped).exists(), skipped)
        # Nested node_modules symlinked as a whole directory.
        self.assertTrue((wt / "sub" / "node_modules").is_symlink())
        self.assertTrue((wt / "sub" / "node_modules" / "dep" / "x.js").is_file())

    def test_create_reuses_existing(self):
        wt1 = create_worktree(self.repo, "again")
        wt2 = create_worktree(self.repo, "again")
        self.assertEqual(wt1, wt2)

    def test_land_clean_applies_and_cleans_up(self):
        wt = create_worktree(self.repo, "landme")
        (wt / "a.txt").write_text("line one\nline two edited\n")
        (wt / "new.txt").write_text("brand new\n")  # untracked in worktree
        result = land_worktree(self.repo, "landme")
        self.assertTrue(result.ok, result.message)
        self.assertEqual((self.repo / "a.txt").read_text(),
                         "line one\nline two edited\n")
        self.assertEqual((self.repo / "new.txt").read_text(), "brand new\n")
        self.assertFalse(wt.exists())
        branches = git(self.repo, "branch", "--list", "ds/landme")
        self.assertEqual(branches, "")

    def test_land_conflict_preserves_worktree(self):
        wt = create_worktree(self.repo, "conflicty")
        (wt / "a.txt").write_text("line one\nWORKTREE version\n")
        (self.repo / "a.txt").write_text("line one\nMAIN version\n")
        result = land_worktree(self.repo, "conflicty")
        self.assertFalse(result.ok)
        self.assertTrue(wt.exists(), "worktree must be preserved on conflict")
        self.assertIn("a.txt", result.conflicts or result.message)

    def test_drop_removes_worktree_and_branch(self):
        wt = create_worktree(self.repo, "gone")
        self.assertTrue(wt.exists())
        drop_worktree(self.repo, "gone")
        self.assertFalse(wt.exists())
        self.assertEqual(git(self.repo, "branch", "--list", "ds/gone"), "")


if __name__ == "__main__":
    unittest.main()
