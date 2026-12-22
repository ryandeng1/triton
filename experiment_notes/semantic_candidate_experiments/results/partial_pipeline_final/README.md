# Selective prefetch across a real loop dependence

**Keep this pass opt-in and include the baseline during tuning.** On one
NVIDIA B200, prefetching gave a repeatable gain of up to 1.053× over a
tuned baseline on the FlagGems triangular panel solve. It also caused a
large regression in the full FP32 case with eight right-hand sides.
Reducing the carried payload alone failed to recover that loss.

## Measurements

N is the matrix order. K is the number of right-hand sides per matrix.
Each time is in microseconds for a batch of 256, including the copy.
All three configurations independently selected one warp on every case.
The last two columns show the configuration selected by the timing
screen and its speedup on the fresh inputs.

| Type | N | K | Off | Both reads | Two-register budget | Selected | Speedup |
|---|---:|---:|---:|---:|---:|---|---:|
| FP32 | 128 | 8 | 35.356 | 45.672 | 47.216 | Off | 1.000× |
| FP32 | 95 | 8 | 30.592 | 29.080 | 30.964 | Both | 1.053× |
| FP64 | 128 | 8 | 54.260 | 54.352 | 54.056 | Diagonal | 1.005× |
| FP32 | 128 | 1 | 20.924 | 20.880 | 20.904 | Off | 1.000× |
| FP32 | 128 | 2 | 21.564 | 21.076 | 21.408 | Both | 1.023× |
| FP64 | 95 | 2 | 19.596 | 18.824 | 18.776 | Diagonal | 1.042× |

With K=1, both options emitted the baseline binary at each warp count.
The small timing differences in that row are noise. With K>1, all 20
unlimited builds carried both reads. The budget selected the diagonal in
18 builds and the panel in the two eight-warp FP64 builds.

| Type | N | K | Both vs off, one warp | Budget vs off, one warp | Both vs off, provider four warps | Budget vs off, provider four warps |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 128 | 8 | 0.773× | 0.749× | 1.067× | 0.996× |
| FP32 | 95 | 8 | 1.053× | 0.989× | 0.997× | 0.993× |
| FP64 | 128 | 8 | 0.998× | 1.005× | 1.018× | 1.022× |
| FP32 | 128 | 1 | 0.999× | 0.999× | 1.002× | 0.999× |
| FP32 | 128 | 2 | 1.023× | 1.006× | 0.864× | 0.800× |
| FP64 | 95 | 2 | 1.044× | 1.042× | 1.008× | 0.991× |

**Why the baseline matters.** At the provider's four warps, FP32 N=128
K=8 went from 88.692 to 83.080 µs with both reads. One warp was much
faster overall and reversed that conclusion. Registers per thread went
from 128 to 168 with both reads and to 132 with just the diagonal. None
of those three builds spilled. The [compiled text size](text_bytes.json)
went from 48,512 bytes to 94,336 and 93,056 bytes respectively. These
are byte sizes of the kernel's ELF text section from `readelf -SW` on
the cached cubins matched by SHA-256. The experiment does not isolate
the contributions of instruction footprint, scheduling and occupancy.

**Next experiment.** Test a shared loop body with guarded prefetching,
so the fast and fallback paths can reuse the large unrolled arithmetic.
Measure the extra predicates and live values against the reduction in
code size. Keep K=1 and the alias check as negative controls, and compare
identical warp counts as well as independently tuned choices.

## How the compiler decides

The [source survey](../ownership_final/survey/README.md) flagged 54 loops
with a possible replicated advancing input and a read sharing a store's
argument. We tested one of those candidates, the FlagGems
[`_panel_solve_kernel`](../../vendor/partial_pipeline/triangular_solve.py).
Each program solves one right-hand side a panel at a time. The previous
solution rows must be visible before the next panel can use them.

The CUDA option `enable_drf_prefetch=True` assumes a data-race-free
invocation with ordinary global memory. It is disabled by default.
The [analysis](../../../../lib/Analysis/GlobalMemoryEffects.cpp) identifies
individual reads that can move. It never uses the kernel name, parameter
positions, allocation identities or a frontend label.

1. Find a grid axis on which the loop bounds and step agree across programs.
   For each unconditional advancing load, track whether its pointer and
   mask are equal across that axis at the same iteration. An induction
   variable can participate in this proof. Values read from memory cannot
   establish equality here.
2. Check participation. For a loop inside a branch, require a condition
   equal across the axis, or prove that program IDs zero and one both
   enter that arm of a direct comparison against a constant. Guard the
   actual grid extent at runtime. In this kernel the first K programs
   solve and the remaining programs copy the matrix. With K=1, even a
   grid of 17 programs along y supplies only one solver.
3. A write to any active byte of a replicated read would race with
   another program reading that byte. This includes a write by the
   current program. A CTA barrier can order operations in one program
   but cannot order those two programs. The conclusion applies only to
   the proven reads. Distinct pointer arguments can still alias.
4. The [pass](../../../../lib/Dialect/Triton/Transforms/PrefetchReplicated.cpp)
   loads the first selected inputs before the loop and carries them in
   `scf.for`. At the top of each iteration it issues ordinary loads for
   the next iteration if one exists. It recomputes the original addresses,
   masks and fill values for that iteration. The rest of the body consumes
   the current values in its original order. Fewer than two trips or an
   insufficient grid takes the original loop.

The panel and diagonal reads qualify. The right-hand side varies with
the program ID. The previous solution and left block are read inside
`if start > 0`. All three stay in place, along with the solution store
and CTA barrier. The transformation overlaps independent reads with
current work using loop-carried values. It adds no asynchronous copy
instructions and does not reduce the logical number of loads.

The **optional budget** `drf_prefetch_max_regs` limits the estimated extra
payload carried per thread. For each read, multiply the element width by
the per-thread element count in the layout and round up to 32-bit words.
Consider cheaper loads first, breaking ties in program order. Zero
disables the limit. This estimate excludes address calculations, live
temporaries and backend allocation decisions. It cannot cap the physical
register count.

The pass currently covers a single signed i32 loop starting at zero,
with a constant positive step and no existing loop-carried values. It
requires a single CTA per program and rejects cluster launch control,
volatile accesses, atomics, unmodeled effects and unsupported control
flow. The proof does not cover general early returns, flattening several
program axes into one ID, or conditional future reads. A copy of the
original loop increases code size and can affect register allocation
even on the fast path.

## Experiment design

The [driver](../../partial_pipeline_experiment.py) uses FlagGems
[revision and extraction details](../../vendor/partial_pipeline/provenance.json).
The JIT signature and body match lines 253–419 byte for byte. The local
launcher wraps fixed tuple arguments in `tl.constexpr` to preserve
the provider's `.value` access. No memory properties are supplied.

All runs use 256 matrices, non-unit diagonal, the original two-dimensional
launch with `COPY=True`, row-major inputs and column-major outputs.
N=128 uses a lower triangular solve and N=95 uses an upper triangular solve
with a partial final panel. The panel width is 32 in FP32 and 16 in FP64.
The coefficient copy and the solve are timed together. Timings exclude
allocation, compilation, host dispatch, tuning and the reference solve.

The baseline uses the default compiler. The two pass configurations have
an unlimited budget and a budget of two 32-bit words per thread. The
smaller budget was chosen after an initial experiment showed a regression
on FP32 N=128 K=8 with one warp. This is an exploratory comparison on the
same shapes. The provider launches four warps. The independent tuning
screen considers one, two, four and eight warps for each configuration.
The joint choice also permits leaving the pass off.

Each screen uses seven shuffled timing rounds. Choices are frozen before
three additional input seeds with 13 shuffled rounds per seed. CUDA events
time graphs of eight launches per replay. Times are medians of per-seed
medians. Speedups use the median of the paired ratios per seed, then the
median across seeds. If the joint choice selects the baseline, the
comparison uses that same measurement and yields exactly 1.0.

The numerical oracle is CPU FP64 `torch.linalg.solve_triangular` on the
actual inputs. Absolute and relative tolerances are 3e-6 and 2e-5 for
FP32, 2e-13 and 2e-12 for FP64. The driver also checks same-launch bitwise
agreement, the full copied coefficient matrix including the unused
triangle, input integrity and output guards.

All 288 validation runs passed. Maximum absolute errors were 1.009e-6
in FP32 and 1.333e-15 in FP64, rounded up. All 72 builds matched the
baseline TTIR for their launch. All 153 lit tests and 450 Python tests in
the suites below passed.

An additional overlapping-storage check exercises the K=1 binary with
one batch and 16 independent copy programs. The solution aliases part
of the last row of the coefficient input. A previous panel changes the
last diagonal from 1 to 2, so the final solution entry must be 6/2 = 3.
Prematurely reading the old diagonal could return 6. The copy programs
use a separate original matrix in this check.
All 12 builds returned 3.

## Reproduction

The [environment](environment.json) records the B200, CUDA 13.0, PyTorch
2.14.1+cu130 and local Triton 3.9.0 build. The local compiler overrides the
Triton 3.8 dependency declared by the installed PyTorch. From the Triton
root with that build environment activated, use a new output directory.

```bash
make
(cd build/cmake.* && ninja triton-opt && lit -j6 -v test/Triton/ test/TritonGPU/)
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
python experiment_notes/semantic_candidate_experiments/partial_pipeline_experiment.py --output /tmp/panel-rerun
```

See [results](summary.json), [verification](verification.log),
[compiler tests](lit.log), [Python tests](runtime.log) and the
[TTIR, TTGIR and PTX archive](code.tar.gz). The six `f*.json.gz` files
retain raw measurements, randomized launch order, validation data,
loop summaries, code hashes, register use and spills.
