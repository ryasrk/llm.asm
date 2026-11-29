"""Git worktrees, scope checks and the sandboxed generator run."""
import re
import shutil
from pathlib import Path

from . import config
from .util import sh


def rev(r="HEAD", cwd=config.ROOT):
    return sh(["git", "rev-parse", r], cwd=cwd).stdout.strip()


def add(path, at, branch=None):
    path = Path(path)
    if path.exists():
        remove(path)
    cmd = ["git", "worktree", "add", "-q"] + (["-b", branch] if branch else ["--detach"]) + [str(path), at]
    sh(cmd, cwd=config.ROOT)
    return path


def remove(path):
    sh(["git", "worktree", "remove", "--force", str(path)], cwd=config.ROOT, check=False)
    shutil.rmtree(path, ignore_errors=True)
    sh(["git", "worktree", "prune"], cwd=config.ROOT, check=False)


def changed(ws, base):
    tracked = sh(["git", "diff", "--name-only", base], cwd=ws).stdout.split()
    untracked = sh(["git", "ls-files", "--others", "--exclude-standard"], cwd=ws).stdout.split()
    return set(tracked) | set(untracked)


def scope(ws, base):
    files = changed(ws, base) - {config.NOTES}
    bad = sorted(files - config.ALLOWED)
    if bad:
        return False, f"files outside the allowed set changed: {bad}"
    if config.GEN not in files:
        return False, "no change to the generator"
    return True, "only the generator changed"


def patch(ws, base):
    return sh(["git", "diff", base, "--", config.GEN], cwd=ws).stdout


def clean(tree):
    """The judge tree must stay exactly at its commit (ignored build dirs excepted)."""
    st = sh(["git", "status", "--porcelain"], cwd=tree).stdout.strip()
    return st == "", st


def generate(src, out, secret_dirs=(), timeout=180):
    """Run a (possibly untrusted) generator: read-only filesystem, no network, private /tmp,
    secrets hidden. Its stdout becomes the PTX include."""
    src = Path(src).resolve()
    cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
           "--unshare-net", "--unshare-pid", "--die-with-parent"]
    for d in secret_dirs:
        cmd += ["--tmpfs", str(d)]
    cmd += ["--chdir", str(src.parent.parent), config.PY, str(src)]
    r = sh(cmd, check=False, timeout=timeout)
    if r.returncode != 0:
        return False, r.stderr[-2000:]
    Path(out).write_text(r.stdout)
    return True, ""


ENTRY = re.compile(r"\.visible\s+\.entry\s+(\w+)\s*\(([^)]*)\)", re.S)


def signatures(ptx):
    return {m.group(1): re.sub(r"\s+", " ", m.group(2)).strip() for m in ENTRY.finditer(ptx)}


def bodies(ptx):
    """entry name -> its text (for detecting which kernels a change touched)."""
    parts = {}
    idx = [(m.start(), m.group(1)) for m in ENTRY.finditer(ptx)] + [(len(ptx), None)]
    for (s, n), (e, _) in zip(idx, idx[1:]):
        parts[n] = ptx[s:e]
    return parts
