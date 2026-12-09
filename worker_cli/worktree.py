"""ds-compatible worktree management: .ds-worktrees/<name> on ds/<name>."""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

SKIP_NODE_MODULES = {".vitest-cache", ".vite", ".vite-temp", ".cache"}
SIMPLE_LINKS = (".venv", "venv", ".env", ".env.local")
PRUNE_DIRS = {".git", ".ds-worktrees", ".venv", "venv", "node_modules", "__pycache__"}


def validate_name(name: str) -> str:
    n = (name or "").strip()
    if not n or "/" in n or "\\" in n or n in (".", "..") or ".." in n or n.startswith("-"):
        raise ValueError(f"invalid worktree/run name: {name!r}")
    return n


def branch_name(name: str) -> str:
    return f"ds/{validate_name(name)}"


def worktree_path(repo, name: str) -> Path:
    return Path(repo) / ".ds-worktrees" / validate_name(name)


def _git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, text=True)


def _git_ok(repo, *args):
    r = _git(repo, *args)
    return r.stdout.strip() if r.returncode == 0 else None


def repo_root(path) -> Path | None:
    r = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                       capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    return Path(r.stdout.strip())


def main_repo_root(path) -> Path | None:
    top = repo_root(path)
    if top is None:
        return None
    parts = top.parts
    if ".ds-worktrees" in parts:
        idx = parts.index(".ds-worktrees")
        return Path(*parts[:idx]) if idx else Path(top.anchor)
    return top


def _symlink(src, dest):
    try:
        os.symlink(str(src), str(dest))
    except FileExistsError:
        pass


def link_deps(repo, wt):
    repo = Path(repo)
    wt = Path(wt)
    for name in SIMPLE_LINKS:
        src = repo / name
        dest = wt / name
        if os.path.lexists(src) and not os.path.lexists(dest):
            _symlink(src, dest)
    main_nm = repo / "node_modules"
    if main_nm.is_dir() and not main_nm.is_symlink():
        dest_nm = wt / "node_modules"
        if dest_nm.is_symlink():
            dest_nm.unlink()
        dest_nm.mkdir(exist_ok=True)
        for child in sorted(main_nm.iterdir(), key=lambda p: p.name):
            if child.name in SKIP_NODE_MODULES or child.name.startswith(".pnpm-task-run-state"):
                continue
            dest = dest_nm / child.name
            if not os.path.lexists(dest):
                _symlink(child, dest)
    # Nested node_modules (depth <= 4), pruning .git/.ds-worktrees/etc.
    for dirpath, dirnames, _files in os.walk(repo):
        rel = Path(dirpath).relative_to(repo)
        if rel.parts and rel.parts[0] == ".ds-worktrees":
            dirnames[:] = []
            continue
        keep = []
        for d in list(dirnames):
            child_rel = rel / d
            if d == "node_modules" and len(child_rel.parts) >= 2 and len(child_rel.parts) <= 4:
                dest = wt / child_rel
                if not os.path.lexists(dest):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    _symlink(Path(dirpath) / d, dest)
                continue  # never descend into node_modules
            if d in PRUNE_DIRS:
                continue
            keep.append(d)
        dirnames[:] = keep
    return wt


def create_worktree(repo, name: str, base_ref="HEAD") -> Path:
    repo = Path(repo)
    name = validate_name(name)
    wt = worktree_path(repo, name)
    branch = branch_name(name)
    if wt.exists():
        if (wt / ".git").exists() or os.path.lexists(wt / ".git"):
            link_deps(repo, wt)
            return wt
        # Stale non-worktree directory at the path: remove and recreate.
        import shutil
        shutil.rmtree(wt)
    exists = _git_ok(repo, "rev-parse", "--verify", f"refs/heads/{branch}") is not None
    wt.parent.mkdir(parents=True, exist_ok=True)
    if exists:
        r = _git(repo, "worktree", "add", str(wt), branch)
    else:
        r = _git(repo, "worktree", "add", "-b", branch, str(wt), base_ref or "HEAD")
    if r.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {(r.stderr or r.stdout).strip()}")
    link_deps(repo, wt)
    return wt


def drop_worktree(repo, name: str) -> bool:
    repo = Path(repo)
    name = validate_name(name)
    wt = worktree_path(repo, name)
    branch = branch_name(name)
    dropped = False
    if os.path.lexists(wt):
        r = _git(repo, "worktree", "remove", "--force", str(wt))
        dropped = r.returncode == 0
        if not dropped and os.path.lexists(wt):
            import shutil
            shutil.rmtree(wt, ignore_errors=True)
            _git(repo, "worktree", "prune")
            dropped = True
    if _git_ok(repo, "rev-parse", "--verify", f"refs/heads/{branch}") is not None:
        _git(repo, "branch", "-D", branch)
        dropped = True
    return dropped


@dataclass
class LandResult:
    ok: bool
    name: str
    conflicts: list = field(default_factory=list)
    message: str = ""
    branch: str = ""
    worktree: Path | None = None


def _conflicted_files(repo):
    out = []
    r = _git(repo, "status", "--short")
    for line in r.stdout.splitlines():
        if len(line) < 4:
            continue
        xy = line[:2]
        path = line[3:].strip()
        if "U" in xy or xy in ("AA", "DD"):
            out.append(path.split(" -> ")[-1])
    return out


def _unstage_dep_symlinks(wt) -> None:
    """Remove link_deps symlinks from the index so the land patch excludes them."""
    wt = Path(wt)
    rels = []
    for name in SIMPLE_LINKS:
        p = wt / name
        if p.is_symlink():
            rels.append(name)
    top_nm = wt / "node_modules"
    if top_nm.is_dir() and not top_nm.is_symlink():
        for child in sorted(top_nm.iterdir(), key=lambda p: p.name):
            if child.is_symlink():
                rels.append(f"node_modules/{child.name}")
    for dirpath, dirnames, _files in os.walk(wt):
        dirnames[:] = [d for d in dirnames if d not in (".git", ".ds-worktrees")]
        for d in dirnames:
            full = Path(dirpath) / d
            if d == "node_modules" and full.is_symlink():
                rels.append(str(full.relative_to(wt)))
        dirnames[:] = [d for d in dirnames
                       if not (Path(dirpath) / d).is_symlink()]
    for rel in dict.fromkeys(rels):
        _git(wt, "rm", "-r", "--cached", "--ignore-unmatch", "--", rel)


def land_worktree(repo, name: str, keep: bool = False) -> LandResult:
    main = main_repo_root(repo) or Path(repo)
    name = validate_name(name)
    wt = worktree_path(main, name)
    branch = branch_name(name)
    if not wt.exists():
        return LandResult(False, name, [], f"worktree {name!r} not found at {wt}",
                          branch, wt)
    status = _git(wt, "status", "--short")
    if status.stdout.strip():
        _git(wt, "add", "-A")
        _unstage_dep_symlinks(wt)
        staged = _git(wt, "status", "--short").stdout.strip()
        if staged:
            r = subprocess.run(
                ["git", "-C", str(wt), "-c", "commit.gpgsign=false",
                 "commit", "-m", f"worker: land {name} (temp)"],
                capture_output=True, text=True)
            if r.returncode != 0:
                return LandResult(False, name, [],
                                  f"could not commit worktree changes: {r.stderr.strip()}",
                                  branch, wt)
    base = _git_ok(main, "merge-base", "HEAD", branch)
    if not base:
        return LandResult(False, name, [], f"no merge base for {branch}", branch, wt)
    diff = subprocess.run(["git", "-C", str(main), "diff", "--binary", f"{base}..{branch}"],
                          capture_output=True)
    if diff.returncode != 0:
        return LandResult(False, name, [], diff.stderr.decode(errors="ignore").strip(),
                          branch, wt)
    if not diff.stdout.strip():
        if not keep:
            drop_worktree(main, name)
        return LandResult(True, name, [], "nothing to land", branch, wt)
    patch_path = None
    try:
        with tempfile.NamedTemporaryFile("wb", suffix=".patch", delete=False) as tf:
            tf.write(diff.stdout)
            patch_path = tf.name
        r = subprocess.run(["git", "-C", str(main), "apply", "--3way", patch_path],
                           capture_output=True, text=True)
    finally:
        if patch_path:
            try:
                os.unlink(patch_path)
            except OSError:
                pass
    if r.returncode == 0:
        if not keep:
            drop_worktree(main, name)
        return LandResult(True, name, [], f"landed {name}", branch, wt)
    conflicts = _conflicted_files(main)
    if not conflicts:
        # Fall back to files named in apply output / dirty tracked files.
        seen = []
        for line in _git(main, "status", "--short").stdout.splitlines():
            if len(line) >= 4 and not line.startswith("??"):
                seen.append(line[3:].strip().split(" -> ")[-1])
        conflicts = seen
    detail = (r.stderr or r.stdout or "").strip()
    msg = f"land of {name!r} conflicted: {', '.join(conflicts) or 'see git apply output'}"
    if detail:
        msg += f"\n{detail}"
    return LandResult(False, name, conflicts, msg, branch, wt)
