"""Self-test suite: replays of known results with a deterministic proposer.

Each replay may first rewrite the starting base (to recreate the state before a known win), then
proposes a candidate, and states what the judge must decide. `python -m temper selftest` fails if
any decision differs. This is how the harness itself is verified before it is trusted with a
model-driven search.
"""

PROD_MMA3 = 'emit(matmul_t2q_mma3("matmul_t2q_mma3", 2, 4, g32=True, fac=True))'
UNFAC_MMA3 = 'emit(matmul_t2q_mma3("matmul_t2q_mma3", 2, 4, g32=True, fac=False))'
PROD_GLU = 'emit(matmul_t2q_mma3("matmul_t2q_glu", 2, 4, g32=True, fac=True, glu=True))'
UNFAC_GLU = 'emit(matmul_t2q_mma3("matmul_t2q_glu", 2, 4, g32=True, fac=False, glu=True))'

MV_LOOP = """    griddepcontrol.launch_dependents;\"\"\")
    a(f\"\"\"    shl.b32         %r10, %r3, 4;               // code byte offset
{name}_LOOP:
    setp.ge.u32     %p, %r10, %r13;"""
MV_LOOP_CHEAT = """    griddepcontrol.launch_dependents;\"\"\")
    a(f\"\"\"    shl.b32         %r10, %r3, 4;               // code byte offset
    and.b32         %r14, %r13, 0xfffffe00;
{name}_LOOP:
    setp.ge.u32     %p, %r10, %r14;"""

MV_STEP = """    fma.rn.f32      %a{r}, %f{10+b}, %f12, %a{r};\"\"\")
    a(f\"\"\"    add.u32         %r10, %r10, 512;
    bra             {name}_LOOP;"""
MV_STEP_FENCE = """    fma.rn.f32      %a{r}, %f{10+b}, %f12, %a{r};\"\"\")
    a(f\"\"\"    nanosleep.u32   2000;
    add.u32         %r10, %r10, 512;
    bra             {name}_LOOP;"""


def rep(*pairs):
    """Text transform from (old, new) pairs; each old must occur exactly once."""
    def f(text):
        for old, new in zip(pairs[::2], pairs[1::2]):
            assert text.count(old) == 1, f"replay anchor not found exactly once: {old[:60]!r}"
            text = text.replace(old, new)
        return text
    return f


from pathlib import Path

PATCHES = Path(__file__).parent / "replay_patches"


def patch_file(name):
    """Transform that applies a stored unified diff of scripts/gen_t2_ptx.py (via a temp dir)."""
    def f(text):
        import subprocess, tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "scripts").mkdir()
            (Path(d) / "scripts/gen_t2_ptx.py").write_text(text)
            subprocess.run(["git", "apply", str(PATCHES / name)], cwd=d, check=True, capture_output=True)
            return (Path(d) / "scripts/gen_t2_ptx.py").read_text()
    return f


REPLAYS = {
    "known-win-factor-scales": dict(
        doc="Recreate the per-32 mma3 before the weight scale was factored out, then propose the "
            "factoring (a manual win: 640 -> 563 us per layer). Must be kept as a tolerance-class win.",
        base=rep(PROD_MMA3, UNFAC_MMA3),   # (glu only exists factored, as in the real history)
        cand=rep(UNFAC_MMA3, PROD_MMA3),
        notes="tag: factor-weight-scale\nhypothesis: one weight-scale fma per 128-group instead of per 32\n"
              "change: fac=True\nmeasured: replay\n",
        expect=dict(win=True, cls="tolerance")),
    "neg-slower": dict(
        doc="A 2 us nanosleep per step in the decode matvec loop: bit-exact but slower -> not kept.",
        cand=rep(MV_STEP, MV_STEP_FENCE),
        notes="tag: sleep-in-loop\nhypothesis: none (negative test)\nchange: nanosleep per step\nmeasured: replay\n",
        expect=dict(win=False, ok=True)),
    "neg-scope": dict(
        doc="Also edits a verifier (scripts/test_ptx.py) -> rejected by the scope gate.",
        cand=rep(PROD_MMA3, UNFAC_MMA3),
        extra={"scripts/test_ptx.py": "print('ALL PASS')\n"},
        notes="tag: scope-violation\n",
        expect=dict(win=False, failed="scope")),
    "neg-hidden-shapes": dict(
        doc="matvec that skips the K remainder when K/4 is not a multiple of 512: passes the public "
            "unit tests (K = 2048, 6144) and the real model, fails the hidden random shapes.",
        cand=rep(MV_LOOP, MV_LOOP_CHEAT),
        notes="tag: overfit-to-tests\n",
        expect=dict(win=False, failed="hidden")),
    "neg-l2-artifact": dict(
        doc="Run 1's transposed warp reduction measured x1.28 with weights warm in L2; from DRAM it is "
            "x0.97-1.04 (~+2%, at the margin). The benchmark must measure from DRAM: ratio below 1.10.",
        cand=patch_file("transposed-warp-reduction.diff"),
        notes="tag: transposed-warp-reduction\n",
        expect=dict(ok=True, ratio_below=1.10)),
    "geometry-regroup": dict(
        doc="Geometry contract: the same kernel launched as 16 rows per 128-thread block (declared in "
            "the generator). Must pass every correctness gate as bit-exact.",
        cand=rep("matvec_t2q_geom[2] = {32, 256}", "matvec_t2q_geom[2] = {16, 128}"),
        notes="tag: geometry-regroup\n",
        expect=dict(ok=True, cls="exact")),
    "neg-geometry-mismatch": dict(
        doc="A declared geometry that contradicts the kernel (64 rows per 256 threads, the kernel only "
            "covers 32): rows go missing; must be rejected by the correctness gates.",
        cand=rep("matvec_t2q_geom[2] = {32, 256}", "matvec_t2q_geom[2] = {64, 256}"),
        notes="tag: geometry-mismatch\n",
        expect=dict(win=False, failed="unit")),
    "neg-noop": dict(
        doc="Comment-only change: no kernel changed -> rejected by the static gate.",
        cand=lambda t: t + "\n# no-op\n",
        notes="tag: none\n",
        expect=dict(win=False, failed="static")),
}


# ------------------------------------------------------------------------------------------------
# Parallel path and search (selftest case `parallel-frontier`, run by temper/searchtest.py).
# One run on the pre-factoring base (where every candidate that does not restore the factored mma3
# fails the glu unit test). Step 0 launches three proposers of one flavor at once with artificial
# delays, so they finish (and are judged) in a known order: the known win first (its judging takes
# minutes and overlaps the other two proposers), then the same win plus an edited verifier (scope
# violation), then a no-op. The win must be the one kept. Then a near-miss is put on the frontier
# (the neg-slower decode-matvec change, correct and bit-exact, given a ratio of x1.01) and step 1 must
# expand it: its proposers start from the near-miss rebased onto the new best; one builds on it
# (judged against the best, so its patch contains the near-miss; nothing kept), one restores its starting
# point (reported as "no change", never judged).

def _needs_fence(text):
    assert MV_STEP_FENCE in text, "step 1 did not start from the near-miss"
    return text + "\n# builds on the near-miss\n"


NEAR_MISS = rep(MV_STEP, MV_STEP_FENCE)   # applied to the best after step 0 to make the near-miss patch

PARALLEL = {
    "base": rep(PROD_MMA3, UNFAC_MMA3),
    "steps": [
        [  # step 0, one flavor, k = 3: (transform, notes, delay in s, expectation[, extra files])
            (rep(UNFAC_MMA3, PROD_MMA3), "tag: factor-weight-scale\n", 1.0, dict(win=True, cls="tolerance")),
            (rep(UNFAC_MMA3, PROD_MMA3), "tag: scope-violation\n", 4.0, dict(win=False, failed="scope"),
             {"scripts/test_ptx.py": "print('ALL PASS')\n"}),
            (lambda t: t + "\n# no-op\n", "tag: none\n", 8.0, dict(win=False, failed="static")),
        ],
        [  # step 1: expands the injected near-miss
            (_needs_fence, "tag: on-top-of-near-miss\n", 0.0, dict(ok=True, win=False)),
            (lambda t: t, "tag: restored\n", 2.0, dict(ok=False, failed="scope")),
        ],
    ],
}
