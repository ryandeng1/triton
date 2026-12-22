# Predicting prefetch performance from loop participation

**Use the wave estimate to rule out costly variants.** Across 66 launches
on one B200, every prefetch variant predicted to add a wave of loop
participants was slower. With unchanged wave counts the measured speedups
ranged from 0.739× to 1.159×. A separate timing screen was useful for
deciding which of the remaining variants to run.

![Distribution of prefetch throughput changes grouped by the predicted change in waves](wave_effects.png)

The chart covers 128 pairs of prefetch and baseline launches. It excludes
two single-program RWKV candidates with no peer. All 34 extra-wave pairs
lost at least 13% throughput. Of 94 equal-wave pairs, 26 gained more than
2%, 63 lost more than 2%, and five were within 2% of baseline.

## Why counting programs in the loop matters

At FP32 N=128 K=8 and batch 197 the unchanged FlagGems kernel launches
4,728 programs. Only the first eight IDs along y solve each matrix.
The other 16 copy coefficients. The [compiler analysis](../../../../lib/Analysis/GlobalMemoryEffects.cpp#L228)
recognizes the comparison against the program ID and derives the interval
without seeing a kernel name, argument meaning or user annotation.

| Variant | Resident blocks per SM | Device capacity | Waves for all 4,728 | Waves for 1,576 solvers | Time including copy |
|---|---:|---:|---:|---:|---:|
| Baseline | 16 | 2,368 | 2 | 1 | 31.348 µs |
| Duplicated loops | 12 | 1,776 | 3 | 1 | 27.376 µs |
| Shared loop | 8 | 1,184 | 4 | 2 | 39.572 µs |

The whole-grid rule would discard both prefetch variants. The narrower
estimate retains the duplicated loop, which delivered 1.145× in this
case. Copy programs can still compete for resources. This model assumes
the loop participants dominate elapsed time and makes no prediction about
the hardware's precise scheduling order.

## Experimental API

```python
from triton.experimental.semantic_contracts.native import compile_drf_prefetch

plan = compile_drf_prefetch(kernel, args, grid=grid, options={"num_warps": 1})
info = plan.report()
print(info["participants"], info["other_programs"], info["shortlist"])
plan(*args)
```

Pass the full positional argument tuple, including constexprs. As with the
underlying [prefetch transformation](../partial_pipeline_final/README.md#how-the-compiler-decides),
the caller assumes data-race freedom. No frontend ownership or read-only
labels are needed. Compilation makes no trial launches. The plan binds
the device, scalar values and tensor metadata. For another valid launch
of the same specialization, `plan.report(grid=new_grid)` and
`plan(*args, grid=new_grid)` recompute the decision from the new grid.
The caller remains responsible for the validity of the launch and buffers.

1. The [native pass](../../../../lib/Dialect/Triton/Transforms/PrefetchReplicated.cpp#L97)
   records the peer axis, loop's enclosing program-ID interval, trip
   information and selected load count in CUDA compilation metadata.
   The peer axis and restricted axis can differ. The range is exact for
   a top-level loop or a supported direct ordered comparison of a program
   ID with a constant, including the opposite arm. More complex conditions
   can still allow legal prefetch while providing no profitability estimate.
2. The [selector](../../../../python/triton/experimental/semantic_contracts/prefetch.py)
   loads up to three compiled kernels. It reuses the [CUDA residency query](../../../../python/triton/experimental/semantic_contracts/native.py)
   with the actual launch shared memory. It intersects the interval with
   the grid, multiplies by the remaining extents and computes
   `ceil(participants / (SM count × resident blocks per SM))`.
3. Unknown participation, an unresolved trip count, fewer than two peers
   or fewer than two trips retain the baseline. A direct signed i32 upper
   bound is resolved from the flat runtime argument list after dropping
   constexprs. The safety guards stay in the generated kernel. The count
   `participants × (trips − 1) × loads` bounds the number of logical loads
   that can move earlier. It cannot estimate cache misses, effective
   latency hiding or bytes saved. Prefetch preserves logical read count.
4. The shortlist always includes baseline. Discard candidates requiring
   local memory or extra participant waves. The trial-free policy chooses
   the surviving prefetch variant with greatest capacity and breaks ties
   in favor of the shared body. This last preference often regressed on
   the independent workload. No default Triton behavior has changed.

## What generalized

The first experiment froze the analytic choices before timing any candidate.
After seeing losses we added a separate, replay-safe benchmark screen.
The reported run below repeats the analytic decisions unchanged, and uses
one input for screening followed by three fresh confirmation inputs.
Speedups are geometric means relative to the same launch with prefetch off.

| Cases | Count | Earlier LICM rule | Whole-grid waves | Participant waves | Participant filter plus screen |
|---|---:|---:|---:|---:|---:|
| Original triangular solves | 6 | 0.994× | 0.994× | 1.015× | 1.026× |
| New grids on two familiar shapes | 20 | 1.001× | 1.011× | 1.033× | 1.036× |
| Three new triangular shapes | 33 | 0.944× | 0.931× | 0.954× | 1.011× |
| RWKV key fusion | 7 | 0.946× | 0.946× | 0.946× | 1.000× |
| All cases | 66 | 0.966× | 0.962× | 0.982× | 1.019× |

The earlier LICM rule accepts zero local memory and either no loss of
residency or a full grid that fits simultaneously. Whole-grid waves
accepts any candidate with zero local memory and no extra waves on the
entire launch. All analytic comparisons use the same tie break and
basic eligibility checks. These are comparisons of the policies applied
to prefetch candidates. No LICM contract was supplied to these kernels.

| Filter | Case/variant pairs kept out of 196 | Cases retaining the fastest | Baseline alone |
|---|---:|---:|---:|
| Earlier LICM rule | 125 | 49/66 | 36 |
| Whole-grid waves | 134 | 52/66 | 30 |
| Participant waves | 160 | 66/66 | 17 |

The participant filter discarded 34 extra-wave variants and the two
no-peer variants. It still requires compiling candidates to query their
resources. Its trial-free choice won 29/66 and lost more than 2% throughput
in 32/66. The timing screen chose the fastest in 62/66. It used prefetch
16 times and kept the baseline 50 times. The largest gain was **1.159×**
on FP32 N=80 K=11 at batch 197. No screened selection lost throughput on
the aggregate paired measurement for its case. This is a small study
with correlated launch sizes. The screen was designed after inspecting
the first run, so only its input seeds were fresh.

## Evaluation and reproduction

The [driver](../../participation_experiment.py) uses the unchanged
[triangular solver](../../vendor/partial_pipeline/triangular_solve.py)
at one warp and [RWKV key fusion](../../vendor/partial_pipeline/rwkv_ka_fusion.py)
at four warps. Both come from the same [pinned FlagGems revision](../../vendor/partial_pipeline/rwkv_provenance.json).
The new shapes were FP32 111×5, FP32 80×11 and FP64 119×5, expressed
as N×K. The new batch sizes were absent from the [earlier sweep](../shared_body_final/sweep.json).
RWKV uses a dynamic head count of 32, power-of-two head widths 64 or
128 and grids of 1–4,096 programs. The driver uses known dimensions only
to verify counts. All timings hold warp count and register options fixed.
The [earlier register control](../shared_body_final/README.md#a-register-limit-changes-the-baseline)
shows why this is a limited comparison.

The optional **benchmark-only** screen times the shortlist over seven
shuffled rounds and picks a challenger only if the median baseline time
divided by its median time is at least 1.02. It skips timing for a
singleton list. The public plan never replays arbitrary user kernels.
For validation we time every available variant in 13 shuffled rounds per
confirmation input with eight launches per CUDA graph replay. Speedups
use the median paired ratio over rounds, then the median over inputs.
Fastest counts use medians of per-input median times. Compilation,
selection, validation, tuning and host dispatch are outside the kernel
timings. The reported gains do not include their cost.

All [786 checks](verification.log) passed including 198 public plan
launches. Outputs agree bitwise at the same launch and pass independent
numerical checks. We checked input integrity, guard zones, the full
coefficient copy and unlaunched matrix suffixes. The [compiler tests](lit.log)
passed 153 cases and the [Python tests](runtime.log) passed 466.

From the Triton root with the [recorded environment](environment.json) active,
run the following commands with a fresh output path.

```bash
make
(cd build/cmake.* && ninja triton-opt && lit -j6 -v test/Triton/ test/TritonGPU/)
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
python experiment_notes/semantic_candidate_experiments/participation_experiment.py --output /tmp/participant-study
```

The driver saves the [analytic decisions and hashes](decisions.json),
[screen samples](screens.json), [confirmation samples](samples.json.gz)
and [per-case results](summary.json). The [comparison](comparison.json)
also summarizes retention of the fastest candidate and wave-count changes.

**Next step.** Test the filter on more independent workloads and devices.
For trial-free selection, investigate whether the original schedule already
hides the selected loads. The equal-wave failures show why a count of
movable loads cannot establish a throughput gain.
