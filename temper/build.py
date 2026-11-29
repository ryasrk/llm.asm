"""Build engine binaries in the judge tree with a given PTX include."""
import shutil
import uuid
from pathlib import Path

from . import config
from .util import sh


def build(tree, inc_text, out_bin, defines=()):
    tree = Path(tree)
    inc = tree / config.INC
    orig = inc.read_text()
    rel = f"build/temper-{uuid.uuid4().hex[:8]}"
    try:
        inc.write_text(inc_text)
        flags = "$(AFLAGS) -DGPU" + "".join(f" -D{d}" for d in defines)
        sh(["make", "-s", f"BUILD={rel}", f"GPU_AFLAGS={flags}", f"{rel}/asm-llm-gpu"], cwd=tree, timeout=300)
        Path(out_bin).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tree / rel / "asm-llm-gpu", out_bin)
    finally:
        inc.write_text(orig)
        shutil.rmtree(tree / rel, ignore_errors=True)
    return out_bin
