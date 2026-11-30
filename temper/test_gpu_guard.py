"""Tests for the GPU load / heat guards in util.py (no GPU, no LLM spend):
job_lock (one heavy job at a time, re-entrant for child processes), gpu_lock in serial mode,
thermal_wait (fake temperatures) and cooldown.  Run: python -m temper.test_gpu_guard"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import config, util

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


HOLD = """
import sys, time
sys.path.insert(0, {root!r})
from temper import util
util.JOB_LOCK = __import__('pathlib').Path({lock!r})
with util.job_lock("holder test"):
    print("held", flush=True)
    time.sleep({secs})
"""

TRY = """
import os, sys, time, subprocess
sys.path.insert(0, {root!r})
from temper import util
util.JOB_LOCK = __import__('pathlib').Path({lock!r})
t0 = time.time()
with util.job_lock("waiter test"):
    waited = time.time() - t0
    # a child of the lock holder must not block (re-entrant through the environment)
    c = subprocess.run([sys.executable, "-c", {child!r}], capture_output=True, text=True, timeout=10)
print(f"waited {{waited:.2f}} child {{c.stdout.strip()}}", flush=True)
"""

CHILD = """
import sys, time
sys.path.insert(0, {root!r})
from temper import util
util.JOB_LOCK = __import__('pathlib').Path({lock!r})
t0 = time.time()
with util.job_lock("child"):
    pass
print(f"{{time.time() - t0:.2f}}")
"""


def test_job_lock(tmp):
    lock = str(Path(tmp) / "job.lock")
    root = str(config.ROOT)
    env = {k: v for k, v in os.environ.items() if k != "TEMPER_JOB_LOCK_HELD"}
    h = subprocess.Popen([sys.executable, "-c", HOLD.format(root=root, lock=lock, secs=2)],
                         stdout=subprocess.PIPE, text=True, env=env)
    assert h.stdout.readline().strip() == "held"
    child = CHILD.format(root=root, lock=lock)
    w = subprocess.run([sys.executable, "-c", TRY.format(root=root, lock=lock, child=child)],
                       capture_output=True, text=True, timeout=30, env=env)
    h.wait(timeout=10)
    out = w.stdout.strip().splitlines()
    msg = [ln for ln in out if "waiting for the GPU job lock" in ln]
    check("a second job waits for the first", bool(msg) and "holder test" in msg[0], w.stdout + w.stderr)
    last = out[-1].split() if out else []
    check("... until the first one finishes", len(last) == 4 and float(last[1]) >= 1.0, out)
    check("a job's child process does not deadlock on the lock", len(last) == 4 and float(last[3]) < 1.0, out)
    check("holder info is cleared after release", Path(lock).read_text().strip() == "")


def test_serial_gpu_lock():
    old = config.GPU_SERIAL
    try:
        config.GPU_SERIAL = True
        check("serial mode: a 'shared' GPU lock is exclusive", util.gpu_lock(shared=True).shared is False)
        config.GPU_SERIAL = False
        check("parallel mode: shared stays shared", util.gpu_lock(shared=True).shared is True)
    finally:
        config.GPU_SERIAL = old
    check("prompt lock command follows the mode",
          config.FLOCK_SHARED == ("flock" if config.GPU_SERIAL else "flock -s"))


def test_thermal():
    saved = (util.gpu_temp, time.sleep, config.GPU_MAX_TEMP, config.GPU_RESUME_TEMP, config.GPU_COOL_MAX_S)
    temps, slept, logs = [], [], []
    try:
        util.gpu_temp = lambda: temps.pop(0) if temps else None
        time.sleep = lambda s: slept.append(s)
        config.GPU_MAX_TEMP, config.GPU_RESUME_TEMP, config.GPU_COOL_MAX_S = 80, 70, 900
        util._last_thermal[0] = 0.0
        temps[:] = [65]
        util.thermal_wait(logs.append)
        check("cool GPU: no wait", not slept and not logs)
        util._last_thermal[0] = 0.0
        temps[:] = [84, 78, 72, 69]
        util.thermal_wait(logs.append)
        check("hot GPU: waits until the resume temperature", len(slept) == 3 and not temps, (slept, temps))
        check("... and says so", any("84" in m and "cooling" in m for m in logs), logs)
        slept.clear()
        temps[:] = [90]
        util.thermal_wait(logs.append)
        check("checked at most every 5 s", not slept and temps == [90])
        util._last_thermal[0] = 0.0
        temps[:] = []
        util.thermal_wait(logs.append)
        check("no nvidia-smi: no wait", not slept)
        slept.clear()
        temps[:] = [60]
        util.cooldown(logs.append, seconds=30)
        check("cooldown pauses, then checks the temperature", slept == [30] and not temps, (slept, temps))
    finally:
        util.gpu_temp, time.sleep, config.GPU_MAX_TEMP, config.GPU_RESUME_TEMP, config.GPU_COOL_MAX_S = saved


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_job_lock(tmp)
    test_serial_gpu_lock()
    test_thermal()
    t = util.gpu_temp()
    print(f"  info: current GPU temperature {t} °C")
    print("TEST_GPU_GUARD " + ("PASSED" if not FAILS else f"FAILED: {FAILS}"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
