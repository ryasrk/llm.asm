import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from . import config


def env(extra=None):
    e = os.environ.copy()
    e["PATH"] = config.TOOL_PATH + os.pathsep + e.get("PATH", "")
    if extra:
        e.update(extra)
    return e


def sh(cmd, cwd=None, check=True, timeout=None, input=None, extra_env=None, gpu=False):
    if gpu:
        with gpu_lock(shared=True):
            return sh(cmd, cwd, check, timeout, input, extra_env)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout,
                       input=input, env=env(extra_env))
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(map(str, cmd))[:300]}\n"
                           f"{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r


def sha(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()[:16]


def wjson(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=str))


def rjson(path):
    return json.loads(Path(path).read_text())


GPU_LOCK = Path.home() / "LLM/.gpu.lock"


class gpu_lock:
    """Readers-writer lock on the GPU. Timing measurements take it exclusive (the GPU must be idle
    or the numbers are wrong); every other GPU use (tests, engine runs) takes it shared, so those may
    overlap each other but never a measurement. Shell: `flock -s ~/LLM/.gpu.lock cmd` for GPU work,
    `flock ~/LLM/.gpu.lock cmd` for benchmarks."""

    def __init__(self, shared=False):
        self.shared = shared

    def __enter__(self):
        import fcntl
        self.f = open(GPU_LOCK, "a")
        fcntl.flock(self.f, fcntl.LOCK_SH if self.shared else fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


class Log:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.t0 = time.time()

    def __call__(self, *msg):
        line = f"[temper {time.time() - self.t0:7.1f}s] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(line + "\n")
