"""Paths and thresholds. Every threshold is a Settings field so a run records what it used."""
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

_PKG_PARENT = Path(__file__).resolve().parent.parent
# the llm.asm checkout (server, models, generator): this repo when run from a checkout; for an installed
# package (pip install), LLMASM_ROOT or ~/LLM/llm.asm
ROOT = (Path(os.environ["LLMASM_ROOT"]) if os.environ.get("LLMASM_ROOT") else
        _PKG_PARENT if (_PKG_PARENT / "scripts/server.py").exists() else Path.home() / "LLM/llm.asm")
HOME = Path.home()
TOOL_PATH = str(HOME / ".local/pkgroot/usr/bin")        # make / nasm on this machine (no system packages)
_VENV = HOME / "LLM/.venv/bin/python"
PY = str(_VENV) if _VENV.exists() else sys.executable    # needs numpy + tokenizers
RUNS = Path(os.environ.get("TEMPER_RUNS", HOME / "LLM/temper-runs"))
MODEL = ROOT / "models/tb17-q8_0-yarn.asmbin"
TOKENIZER = ROOT / "models/tb17-q2/tokenizer.json"
WIKI = HOME / "LLM/eval/data/wikitext-2-raw/wiki.test.raw"

GEN = "scripts/gen_t2_ptx.py"          # the only file a proposer may change
INC = "shared/kernels_t2.ptx.inc"      # generated from GEN; never edited directly
NOTES = "TEMPER_NOTES.md"              # proposer's rationale (untracked, allowed)
ALLOWED = {GEN}
LESSONS = ROOT / "temper/lessons"
KNOWLEDGE = ROOT / "temper/knowledge"

# proposers / providers (providers.py, agent.py, proposer.CodexProposer)
DEFAULT_PROPOSER = "claude-code:opus"  # `temper run --proposer` default (today's behaviour)
PROVIDER_TIMEOUT = 600.0      # seconds per HTTP request to a model API (non-streaming turns can be long)
PROVIDER_RETRIES = 5          # retries on 429 / 5xx / timeouts (exponential backoff, Retry-After honoured)
PROVIDER_BACKOFF = 2.0        # first backoff in seconds (doubles, capped at 60)
AGENT_MAX_TURNS = 60          # model turns per ApiProposer attempt
AGENT_MAX_TOKENS = 16000      # max output tokens per turn
AGENT_TOOL_OUTPUT = 12000     # characters of tool output returned to the model (head + tail kept)
AGENT_EFFORT = os.environ.get("TEMPER_EFFORT") or None   # reasoning effort sent to APIs that take one
CODEX_HOME = Path(os.environ.get("CODEX_HOME", HOME / ".codex"))

# GPU load and heat (util.gpu_lock / job_lock / thermal_wait / cooldown). A laptop GPU under several
# overlapping jobs ran at 74 °C / 99 % for hours; these keep one heavy job and one GPU user at a time.
JOB_LOCK = not os.environ.get("TEMPER_NO_JOB_LOCK")             # one run / selftest / promote at a time
GPU_SERIAL = not os.environ.get("TEMPER_GPU_PARALLEL")          # tests and engine runs never overlap
FLOCK_SHARED = "flock" if GPU_SERIAL else "flock -s"            # shell form of the "shared" GPU lock
GPU_MAX_TEMP = float(os.environ.get("TEMPER_GPU_MAX_TEMP", 80))      # °C; 0 disables the guard
GPU_RESUME_TEMP = float(os.environ.get("TEMPER_GPU_RESUME_TEMP", 70))
GPU_COOL_MAX_S = float(os.environ.get("TEMPER_GPU_COOL_MAX_S", 900))  # never wait longer than this
GPU_COOLDOWN_S = float(os.environ.get("TEMPER_COOLDOWN_S", 30))      # pause between steps / rounds


@dataclass
class Settings:
    margin: float = 0.02          # kernel speed win: median base/cand time ratio >= 1 + margin
    win_frac: float = 0.75        # ... and the candidate is faster in at least this share of rounds
    bench_rounds: int = 12        # interleaved A/B rounds per kernel
    e2e_rounds: int = 4           # interleaved end-to-end runs per metric (compared best-of-N)
    e2e_tol: float = 0.05         # end-to-end metrics may not drop by more than this (noise is ~±5-10%)
    e2e_lens: tuple = (512, 1500)
    hidden_cases: int = 6         # random shapes per changed kernel (seeded by the secret)
    tol_rel: dict = field(default_factory=lambda: {   # tolerance class: max error / max |base|
        "matvec_t2q": 1e-5, "matmul_t2q_mma3": 1e-5, "matmul_t2q_glu": 1e-5, "attn_prefill_tcq": 2e-3})
    kl_quick: int = 24            # prompts for the screening KL gate
    kl_full: int = 120            # prompts before a change is kept
    kl_rel: float = 0.25          # mean KL may grow by at most 25% ...
    kl_abs: float = 2e-5          # ... plus this (the per-build noise floor)
    tie_gap: float = 0.1          # a new top-1 flip is tolerated only if the ref's top-2 gap is below this
    golden_n: int = 32            # greedy tokens compared for bit-exact candidates
    # optional memory-safety gate: compute-sanitizer memcheck + racecheck on the hidden tests of the
    # changed kernels (catches out-of-bounds accesses and shared-memory races that value tests can
    # pass by luck). Off by default; enable with TEMPER_SANITIZER=1 once the tool runs on this machine.
    sanitizer: bool = bool(os.environ.get("TEMPER_SANITIZER"))
    sanitizer_bin: str = str(HOME / "LLM/tools/sanitizer/nvidia/cuda_sanitizer_api/bin/compute-sanitizer")
    # parallel proposers and search (search.py)
    max_parallel: int = 3         # proposers running at the same time
    min_reserve_usd: float = 0.25  # with --max-cost: do not start a proposer with less budget than this
    frontier_size: int = 4        # live near-misses kept on the frontier (best scores)
    expand_penalty: float = 0.01  # frontier priority = kernel ratio vs best - penalty * expansions
    near_max_expand: int = 2      # a near-miss leaves the frontier after this many expansions

    def dict(self):
        return asdict(self)
