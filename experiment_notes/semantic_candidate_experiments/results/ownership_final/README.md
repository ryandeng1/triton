# Inferring private loop state from ordinary memory accesses

The new CUDA option `enable_drf_promotion=True` enables a compiler pass that
keeps a repeatedly updated tile as a loop-carried value. The kernel needs
no annotations. The option assumes a data-race-free invocation and ordinary
flat memory with no distinct virtual mappings of the same storage. It is
off by default. The compiler infers which operations qualify.

The [FlagGems kernel](../../vendor/ownership/orgqr.py) that constructs Q
from Householder reflectors was the strongest candidate in our survey.
On an NVIDIA B200 the pass cut device time from 93.80 to 36.28 µs for a
batch of 512 matrices of size 64×64 at the same tuned launch configuration.
The other cases show why both launch settings and fallback cost matter.

## Results

Each row uses all N reflectors and contiguous row-major FP32 data. Provider
launches use the original width of 32 columns and four warps. Tuned launches
select the width and warp count independently for the baseline and the pass.
The two numbers in each launch column give width and warps.

| Batch × M × N | Provider speedup | Baseline launch | Promoted launch | Baseline µs | Promoted µs | Tuned speedup |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 64 × 64 | 1.955× | 32 / 1 | 32 / 1 | 93.80 | 36.28 | 2.584× |
| 256 × 128 × 128 | 2.347× | 32 / 1 | 32 / 4 | 350.93 | 157.90 | 2.223× |
| 384 × 95 × 65 | 1.988× | 16 / 4 | 8 / 2 | 213.62 | 90.31 | 2.367× |
| 1024 × 32 × 32 | 0.991× | 32 / 1 | 16 / 1 | 24.83 | 16.76 | 1.482× |

The 32×32 provider launch has one column program per matrix. The guard
selects the original loop, taking 30.43 µs versus 30.17 µs for the baseline.
Width 16 provides two readers. At width 16 with one warp, enabling the pass
alone gives 2.207×. Against the best screened baseline the gain is 1.482×.
Holding the baseline's selected launch fixed across all four rows gives
2.584×, 2.241×, 1.985× and 1.014× respectively.

All four selected promoted builds reported zero spills. For 128×128 and
one warp the baseline reported four spills and the transformed kernel
reported 34. The pass exposes reuse to the backend. Register allocation
and profitability remain hardware and configuration dependent.

## What the compiler establishes

The [analysis](../../../../lib/Analysis/GlobalMemoryEffects.cpp) and
[transformation](../../../../lib/Dialect/Triton/Transforms/PromotePrivateState.cpp)
operate on the IR after LICM. They use no knowledge of QR, the producer of
the inputs, allocation identities or parameter names.

1. Identify one ordinary load followed by the only store in an unconditional
   entry-block loop. Require the same invariant pointer and mask. In a
   data-race-free execution without synchronization, no other program can
   observe the intermediate writes to active elements.
2. Exclude observers **within** the program. If there are other loads,
   find a grid axis along which each load's address and mask and the loop
   bounds are identical for each iteration. Require more than one program
   along a proven axis at runtime. If the current program wrote a byte
   read by any such load, a second program would read that byte too,
   contradicting race freedom. An update with no other loads needs no peer.
3. Establish distinct addresses **within** the tile. Recognize scalar or
   simple affine vector and matrix accesses. For matrices, check a unit
   inner stride and adequate spacing between outer slices, with an upper
   bound on spacing to prevent wraparound collisions. The check covers
   the entire tile, including masked elements. Both row-major and
   column-major forms occur in the experiment.
4. For a nonempty loop passing the guards, reuse the initializing store's
   value when available, otherwise load the tile once. Carry the stored
   type through `scf.for`, restore the masked load's fill value each
   iteration, and store the result once. Keep the initialization and
   original loop on the fallback path. Zero trips introduce no extra access.

In `orgqr_kernel`, programs differing in `program_id(1)` update different
columns of Q while reading the same coefficient and input column at each
step. The initialization supplies the identity tile. The original TTGIR
loop contains three loads and one store. The fast loop contains two loads
and no store, alongside the original fallback loop. For K positive steps
and V active values the seeded case removes 2KV logical element transfers.
This count describes instructions at the IR level. Cache traffic and spills
can change the actual bytes transferred to device memory.

The pass handles signed unit-step i32 loops with no prior carried values,
one CTA per program and no cluster launch control. It skips unsupported
effects, atomics, volatile accesses, conditional updates, complex address
patterns and hidden memory accesses in reductions. A second reader is
essential for the current proof with additional loads. If there is only
one reader, its input can legally alias its output. An independent range
proof could cover some such cases. This experiment compares the new pass
to the existing compiler and leaves comparison to a range proof open.

## How often does the pattern occur?

The [source survey](survey/README.md) scanned 5,637 files from Triton,
TritonBench, FlagGems, Liger, AITER, Transformer Engine and local vendor
extracts. It found 13,716 JIT definitions and 10,858 distinct normalized
bodies. Among 8,106 loops in those bodies, 2,111 had direct ordinary loads
and stores. The following counts are lexical candidates for review.

| Source criterion | Loops |
|---|---:|
| Matching pointer expressions | 489 |
| At least one matching address appears loop invariant | 31 |
| Also matching stable masks and load before store | 16 |
| Also a program ID in the address dependencies | 7 |
| Also an advancing read rooted at another parameter | 2 |

Most matches move through memory. Of the 489, 460 had an advancing pair,
including five that also had a stable pair. The last two candidates were
FlagGems `orgqr_kernel` and a Liger Ascend backward kernel. Only the former
also showed a possible replicated advancing read. The survey cannot prove
aliasing, execution frequency or which specializations actually run.

The [separate IR screen](ir/summary.json) covered 542 previously saved
TTGIR artifacts, with 236 free of experimental attributes and 156 distinct
after normalization. The baseline symbol filter left 63 loops in 48
functions with loops. No ordinary store used a pointer SSA value defined
outside its loop. This test misses invariant addresses recomputed inside
the loop. Nineteen loops mixed stable reads, varying reads and stores.
Three had both a shared read/write root and a separate read root, all
from CTC loss. The screen scans plain TTGIR, gzip files and xz archives.
The new measurements in `code.tar.gz` stay outside this prior inventory.

**Next experiment.** The source scan found 248 loops reading both a store
root and an advancing input rooted at a different parameter. In 54 loops
across 40 distinct bodies that input could be replicated. Try prefetching
only the proven independent inputs while preserving the real recurrence.
Start with FlagGems triangular solve. Check early returns, partial tiles,
barriers and the number of participating readers before advancing any load.
A second extension is to carry a full tile when only part of it is updated
at each step, merging the updated rows and preserving store rounding.

## Measurement and reproduction

The [driver](../../ownership_orgqr_experiment.py) uses the unchanged
[pinned kernel body](../../vendor/ownership/provenance.json) with a local
launcher. The provider decorator and host wrapper are omitted. Matching
launches have identical TTIR and no experimental argument attributes.
The provider baseline matches the default binary. Both sides disable
DRF LICM and the experimental pipeline options. Timing excludes allocation,
QR factorization, host dispatch, compilation, validation and tuning.

The screen uses widths 8, 16, 32 and warp counts 1, 2, 4, 8 with seven
shuffled timing rounds. The lowest median per family is frozen before
three fresh input seeds, each with 13 shuffled rounds of CUDA graphs with
eight launches per replay. Times are medians of per-seed medians. Speedups
are medians of per-seed medians of paired ratios, so they may differ
slightly from ratios of the displayed times.

All 416 validation runs passed, including column-major output at the
provider launch. Each promoted result matched its same-launch baseline
bitwise. Both versions agreed with FP64 `torch.linalg.householder_product`
on the packed FP32 factors from `torch.geqrf` within absolute tolerance
3e-6 and relative tolerance 2e-5. Maximum absolute error was 3.32e-7.
Input bytes and output guard regions were unchanged. The masked 95×65
column-major layout uses the fallback because stride 95 is below tile
height 128. The row-major layout takes the fast path. The recorded
`guard_passes` values are predictions from the launch parameters. They
match the emitted TTGIR conditions on all 52 promoted builds. No branch
counters were added to the timed kernels.

The run used local Triton 3.9.0 with PyTorch 2.14.1+cu130 on a single B200.
This overrides the Triton 3.8 dependency declared by the installed PyTorch.
See [environment](environment.json), [timings and resources](summary.json),
[verified hashes and errors](verification.log), [lit](lit.log) and
[pytest](runtime.log). The four `orgqr_*.json.gz` files retain raw
samples, launch orders, checks and resource counts. [Compiler outputs](code.tar.gz)
include TTIR, TTGIR and PTX for all 104 builds.

From the Triton repository with the local build environment activated,
use a fresh output directory for the benchmark.

```bash
make
(cd build/cmake.* && ninja triton-opt && lit -j6 -v test/Triton/ test/TritonGPU/)
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
cd experiment_notes/semantic_candidate_experiments
python ownership_orgqr_experiment.py --output /tmp/orgqr-rerun
python ownership_ir_survey.py --output /tmp/ownership-ir-rerun
```

For the source scan, use Python 3.12 and a sibling `tritonbench` checkout
at the revision in [the survey manifest summary](survey/summary.json).
The first command populates the four pinned source trees over the network.

```bash
python - <<'PY'
from pathlib import Path
import semantic_prevalence_survey as survey
for spec in survey.SPECS:
    survey.fetch(spec, Path("/tmp/semantic-survey-cache"))
PY
python ownership_survey.py --output /tmp/ownership-survey-rerun
```
