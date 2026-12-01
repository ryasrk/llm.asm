"""Checkpoints: a snapshot of the project's files before every turn, so /rewind can undo any change,
including ones made by shell commands, Claude Code or Codex (not only asmcode's own edits).

A shadow git repository in the session directory (GIT_DIR) with the project root as its work tree;
the project's own .git is never touched. The project's .gitignore applies, plus asmcode's usual
skip list (node_modules, build, .venv, ...). Files above MAX_FILE bytes are left out. If a snapshot
takes longer than SLOW_S (a huge tree), checkpoints switch off for the session and say so.
Restoring first snapshots the current state, so a rewind can itself be undone."""
import os
import subprocess
import time
from pathlib import Path

MAX_FILE = 5_000_000
SLOW_S = 8.0
EXCLUDE = ["node_modules/", "__pycache__/", ".venv/", "venv/", "build/", "dist/", ".mypy_cache/", ".pytest_cache/",
           "target/", ".next/", ".cache/", "*.pyc", "*.o", "*.so", "*.gguf", "*.bin", "*.safetensors", "*.asmbin"]


class Checkpoints:
    def __init__(self, root, gitdir):
        self.root, self.gitdir = Path(root).resolve(), Path(gitdir)
        self.disabled = None
        self.ok = bool(_which_git())
        if not self.ok:
            self.disabled = "git is not installed"

    def _git(self, *args, check=True, timeout=60):
        env = dict(os.environ, GIT_DIR=str(self.gitdir), GIT_WORK_TREE=str(self.root), GIT_AUTHOR_NAME="asmcode",
                   GIT_AUTHOR_EMAIL="asmcode@localhost", GIT_COMMITTER_NAME="asmcode",
                   GIT_COMMITTER_EMAIL="asmcode@localhost", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
        r = subprocess.run(["git", *args], cwd=self.root, env=env, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"git {args[0]}: {(r.stderr or r.stdout).strip()[:300]}")
        return r.stdout

    def _init(self):
        if (self.gitdir / "HEAD").exists():
            return
        self.gitdir.mkdir(parents=True, exist_ok=True)
        self._git("init", "-q")
        self._git("config", "core.autocrlf", "false")
        (self.gitdir / "info").mkdir(exist_ok=True)
        (self.gitdir / "info/exclude").write_text("\n".join([".git/", *EXCLUDE]) + "\n")

    def snapshot(self, label):
        """Commit the current files; returns the commit id, or None when checkpoints are off."""
        if self.disabled:
            return None
        t0 = time.time()
        try:
            self._init()
            self._git("add", "-A", ".", timeout=120)
            big = [f for f in self._git("diff", "--cached", "--name-only", "-z").split("\0")
                   if f and (self.root / f).is_file() and (self.root / f).stat().st_size > MAX_FILE]
            if big:
                self._git("rm", "-q", "--cached", "--", *big)
            self._git("commit", "-q", "--allow-empty", "--no-verify", "-m", label[:200])
            sha = self._git("rev-parse", "HEAD").strip()
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
            self.disabled = f"snapshot failed: {e}"
            return None
        if time.time() - t0 > SLOW_S:
            self.disabled = f"the project is too large to snapshot quickly ({time.time() - t0:.0f} s)"
        return sha

    def changed_since(self, sha):
        """Files that differ between checkpoint `sha` and the current tree -> [(status, path)]."""
        cur = self.snapshot("(compare)")
        if not cur:
            return []
        out = self._git("diff", "--name-status", "--no-renames", sha, cur)
        return [tuple(ln.split("\t", 1)) for ln in out.splitlines() if "\t" in ln]

    def restore(self, sha):
        """Make the project's files match checkpoint `sha` (files created since are removed).
        Returns (backup commit of the state before, [(status, path)] changed)."""
        before = self.snapshot("before rewind")
        if not before:
            raise RuntimeError(self.disabled or "checkpoints are off")
        changes = [tuple(ln.split("\t", 1)) for ln in
                   self._git("diff", "--name-status", "--no-renames", sha, before).splitlines() if "\t" in ln]
        for st, path in changes:
            if st == "A":                      # created after the checkpoint
                p = self.root / path
                if p.is_file() or p.is_symlink():
                    p.unlink()
        restore = [path for st, path in changes if st in ("M", "D", "T")]
        if restore:
            self._git("checkout", sha, "--", *restore)
        for st, path in changes:               # drop directories left empty by removed files
            if st == "A":
                d = (self.root / path).parent
                while d != self.root and d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
                    d = d.parent
        self._git("reset", "-q", "--soft", before)
        return before, changes


def _which_git():
    from shutil import which
    return which("git")
