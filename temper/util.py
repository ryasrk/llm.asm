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
        # GPU_SERIAL (the default): "shared" users take the lock exclusive too, so parallel proposers'
        # tests and engine runs queue instead of loading the GPU together (heat on a laptop GPU).
        self.shared = shared and not config.GPU_SERIAL

    def __enter__(self):
        import fcntl
        GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)   # e.g. a fresh install without ~/LLM
        self.f = open(GPU_LOCK, "a")
        fcntl.flock(self.f, fcntl.LOCK_SH if self.shared else fcntl.LOCK_EX)
        if not self.shared:
            thermal_wait()   # holding the lock: nothing else heats the GPU while it cools
        return self

    def __exit__(self, *a):
        import fcntl
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def gpu_temp():
    """GPU core temperature in °C, or None when nvidia-smi is unavailable."""
    for exe in ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"):
        try:
            r = subprocess.run([exe, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                return float(r.stdout.split()[0])
        except (OSError, ValueError, subprocess.TimeoutExpired):
            continue
    return None


_last_thermal = [0.0]


def thermal_wait(log=print):
    """Block while the GPU is at or above config.GPU_MAX_TEMP, until it is back at GPU_RESUME_TEMP
    (at most GPU_COOL_MAX_S). Checked at most every 5 s; a no-op without nvidia-smi."""
    if config.GPU_MAX_TEMP <= 0 or time.time() - _last_thermal[0] < 5:
        return
    _last_thermal[0] = time.time()
    t = gpu_temp()
    if t is None or t < config.GPU_MAX_TEMP:
        return
    t0 = time.time()
    log(f"[temper] GPU at {t:.0f} °C (limit {config.GPU_MAX_TEMP:.0f}): cooling to {config.GPU_RESUME_TEMP:.0f} °C")
    while t is not None and t > config.GPU_RESUME_TEMP and time.time() - t0 < config.GPU_COOL_MAX_S:
        time.sleep(10)
        t = gpu_temp()
    log(f"[temper] GPU at {t} °C after {time.time() - t0:.0f} s of cooling")
    _last_thermal[0] = time.time()


def cooldown(log=print, seconds=None):
    """Pause between heavy phases (search steps, campaign rounds), then wait for the temperature."""
    s = config.GPU_COOLDOWN_S if seconds is None else seconds
    if s > 0:
        log(f"[temper] cooldown {s:.0f} s")
        time.sleep(s)
    _last_thermal[0] = 0.0
    thermal_wait(log)


JOB_LOCK = Path.home() / "LLM/.temper-job.lock"
_JOB_ENV = "TEMPER_JOB_LOCK_HELD"


class job_lock:
    """One heavy Temper job (run, selftest, promote --yes) on this machine at a time. A second one
    waits and says who holds the lock. Re-entrant across processes through an environment variable,
    so a campaign's `temper run` children or a job's own subprocesses do not deadlock."""

    def __init__(self, what):
        self.what = what
        self.f = None

    def __enter__(self):
        import fcntl
        if os.environ.get(_JOB_ENV) or not config.JOB_LOCK:
            return self
        self.f = open(JOB_LOCK, "a+")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.seek(0)
            holder = self.f.read().strip() or "another Temper job"
            print(f"[temper] waiting for the GPU job lock ({JOB_LOCK}), held by: {holder}", flush=True)
            fcntl.flock(self.f, fcntl.LOCK_EX)
        self.f.seek(0)
        self.f.truncate()
        self.f.write(f"pid {os.getpid()}: {self.what} (since {time.strftime('%Y-%m-%d %H:%M:%S')})\n")
        self.f.flush()
        os.environ[_JOB_ENV] = str(os.getpid())
        return self

    def __exit__(self, *a):
        import fcntl
        if self.f is None:
            return
        os.environ.pop(_JOB_ENV, None)
        self.f.seek(0)
        self.f.truncate()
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
