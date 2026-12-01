"""OS sandbox for the commands and programs the agent runs (Linux, bubblewrap).

Policy (the default when `bwrap` works):
- the whole filesystem is read-only; writable: the project root and a private /tmp;
- credentials are hidden (empty directories / files in their place): ~/.ssh, ~/.gnupg, ~/.aws,
  ~/.config/gh, ~/.config/temper (asmcode's provider keys), ~/.codex, ~/.claude credentials, ~/.netrc,
  ~/.docker, ~/.kube, ~/.git-credentials, ~/.pypirc, ~/.npmrc;
- no network (own network namespace) unless the call asks for it and is allowed;
- WSL: Windows interop is cut (/run/WSL hidden, WSL_INTEROP unset): otherwise any `.exe` would run on
  the Windows side, outside every Linux sandbox;
- devices stay visible (GPU work must run);
- own PID namespace (as Codex's Linux sandbox): when the command ends or is killed, or asmcode dies, every
  process it started dies too (a backgrounded `find /` cannot outlive it);
- optional read confinement (`confine_reads`, for benchmarks and untrusted repos, like OpenCode's
  external_directory deny): $HOME, /mnt, /media, /srv and /root are hidden except the project itself.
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


CONFINE_DIRS = ["/mnt", "/media", "/srv", "/root"]


def wrap(argv, root, tmpdir, network=False, home=None, extra_write=(), confine_reads=False):
    """The bwrap command line that runs `argv` under the policy above."""
    ok, b = available()
    if not ok:
        raise RuntimeError(b)
    home = Path(home or Path.home())
    root = Path(root).resolve()
    cmd = [b, "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--unshare-pid", "--proc", "/proc",
           "--bind", str(tmpdir), "/tmp", "--die-with-parent", "--new-session"]
    if Path("/run/WSL").exists():
        cmd += ["--tmpfs", "/run/WSL"]
    hidden = []
    if confine_reads:
        # the project is bound back below, on top (bwrap resolves bind sources outside the new mounts)
        hidden = [h for h in map(Path, [*CONFINE_DIRS, home]) if h.is_dir() and not _inside(root, h)]
        cmd += [a for h in hidden for a in ("--tmpfs", str(h))]
    for d in HIDE_DIRS:
        p = home / d
        if p.is_dir() and not _inside(root, p) and home not in hidden:
            cmd += ["--tmpfs", str(p)]
    for f in HIDE_FILES:
        p = home / f
        if p.is_file() and not _inside(root, p) and home not in hidden:
            cmd += ["--ro-bind", "/dev/null", str(p)]
    # the private /tmp (and read confinement) would hide the interpreter code mode runs with: keep just
    # that visible, read-only (the venv, the stdlib, the executable, libpython; not the rest of e.g. ~/.local)
    cover = [Path("/tmp")] + hidden
    for k in interpreter_paths():
        if any(_inside(h, k) for h in cover) and not _inside(root, k):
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


def interpreter_paths():
    base = Path(sys.base_prefix).resolve()
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    ks = {Path(sys.executable).resolve(), base / "lib" / ver}
    if Path(sys.prefix).resolve() != base:
        ks.add(Path(sys.prefix).resolve())                    # a venv
    ks |= set((base / "lib").glob("libpython3*.so*"))
    return sorted(k for k in ks if k.exists())


def _inside(root, p):
    return p == root or root in p.parents


def private_tmp(session_dir):
    d = Path(session_dir) / "tmp"
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return d
