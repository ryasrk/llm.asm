"""OS sandbox for the commands and programs the agent runs (Linux, bubblewrap).

Policy (the default when `bwrap` works):
- the whole filesystem is read-only; writable: the project root and a private /tmp;
- credentials are hidden (empty directories / files in their place): ~/.ssh, ~/.gnupg, ~/.aws,
  ~/.config/gh, ~/.config/temper (asmcode's provider keys), ~/.codex, ~/.claude credentials, ~/.netrc,
  ~/.docker, ~/.kube, ~/.git-credentials, ~/.pypirc, ~/.npmrc;
- no network (own network namespace) unless the call asks for it and is allowed;
- WSL: Windows interop is cut (/run/WSL hidden, WSL_INTEROP unset): otherwise any `.exe` would run on
  the Windows side, outside every Linux sandbox;
- devices stay visible (GPU work must run), the process dies with asmcode.
A command that must escape (installing outside the project, writing ~/.config) runs unsandboxed only
after the user's explicit yes, in every mode."""
import functools
import os
import shutil
import subprocess
import sys
from pathlib import Path

HIDE_DIRS = [".ssh", ".gnupg", ".aws", ".azure", ".config/gh", ".config/temper", ".config/gcloud", ".codex",
             ".docker", ".kube", ".password-store", ".local/share/keyrings"]
HIDE_FILES = [".netrc", ".git-credentials", ".pypirc", ".npmrc", ".claude/.credentials.json", ".claude.json",
              ".config/asmcode/settings.json"]


@functools.lru_cache(maxsize=1)
def available():
    """(ok, reason): bwrap exists and can create the namespaces it needs."""
    b = shutil.which("bwrap")
    if not b:
        return False, "bubblewrap (bwrap) is not installed"
    try:
        r = subprocess.run([b, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-net", "true"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"bwrap failed: {e}"
    if r.returncode != 0:
        return False, "bwrap cannot create namespaces here: " + " ".join(r.stderr.split())[:160]
    return True, b


def wrap(argv, root, tmpdir, network=False, home=None, extra_write=()):
    """The bwrap command line that runs `argv` under the policy above."""
    ok, b = available()
    if not ok:
        raise RuntimeError(b)
    home = Path(home or Path.home())
    root = Path(root).resolve()
    cmd = [b, "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
           "--bind", str(tmpdir), "/tmp", "--die-with-parent", "--new-session"]
    if Path("/run/WSL").exists():
        cmd += ["--tmpfs", "/run/WSL"]
    for d in HIDE_DIRS:
        p = home / d
        if p.is_dir() and not _inside(root, p):
            cmd += ["--tmpfs", str(p)]
    for f in HIDE_FILES:
        p = home / f
        if p.is_file() and not _inside(root, p):
            cmd += ["--ro-bind", "/dev/null", str(p)]
    # the private /tmp would hide an interpreter or venv that lives under /tmp: keep those visible, read-only
    for k in {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path(sys.executable).resolve().parent}:
        if str(k).startswith("/tmp/") and not _inside(root, k):
            cmd += ["--ro-bind", str(k), str(k)]
    cmd += ["--bind", str(root), str(root)]
    for w in extra_write:
        w = Path(w).expanduser()
        if w.exists():
            cmd += ["--bind", str(w), str(w)]
    if not network:
        cmd += ["--unshare-net"]
    cmd += ["--unsetenv", "WSL_INTEROP", "--chdir", str(root), "--"]
    return cmd + list(argv)


def _inside(root, p):
    return p == root or root in p.parents


def private_tmp(session_dir):
    d = Path(session_dir) / "tmp"
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return d
