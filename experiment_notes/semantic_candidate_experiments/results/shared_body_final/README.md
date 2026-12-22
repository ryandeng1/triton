# Sharing a loop body for race-free prefetch

**Keep both prefetch strategies opt-in.** Sharing the body reduced the
kernel's machine code by 39–49% relative to duplicating it. On the B200,
the largest changes in elapsed time tracked how many solver blocks could
reside on the GPU concurrently. Adding just one matrix to a launch could
reverse which strategy won.

The shared loop won one of six cases when tuning only the warp count.
An additional register limit made the baseline faster in that case.

## What changed in the compiler

The [pass](../../../../lib/Dialect/Triton/Transforms/PrefetchReplicated.cpp)
uses the same [replication and participation proof](../partial_pipeline_final/README.md#how-the-compiler-decides)
and the same one-iteration lookahead as the preceding experiment. It uses
no source annotations or knowledge of the solver. The three CUDA options
used for this comparison are shown below.

| Variant | CUDA keyword arguments | Loop structure |
|---|---|---|
| Baseline | Defaults | Original loop |
| Duplicated | `enable_drf_prefetch=True` | Runtime guard outside two complete loops |
| Shared | `enable_drf_prefetch=True, drf_prefetch_shared_body=True` | One loop, guarded reads |

With sharing, the same guard controls the initial reads and the choice
at each selected load. It requires a second participating program and at
least two iterations. Each iteration issues next-iteration reads only
when the guard holds and a next iteration exists. On the fallback path
the initial carry is unused, and each original load executes at its own
source position. This matters when a store between two loads aliases the
second one. A zero-trip loop issues no loads. The pass preserves the
relative order of other reads, writes and CTA barriers.

All 20 eligible shared builds had one loop and one CTA barrier in TTGIR.
All 20 duplicated builds had two of each. Both carried the panel and
diagonal reads. The median reduction in kernel ELF text size was 44.5%.
Compared with baseline the shared kernel was still 2.8–13.2% larger.
The 48 baseline and duplicated cubins matched the preceding study byte
for byte. With K=1 all three variants produced identical binaries for
each warp count, even with extra copy programs on the grid.

## Unprofiled timings

We used the unmodified [FlagGems kernel](../../vendor/partial_pipeline/triangular_solve.py)
and the [original study design](../partial_pipeline_final/README.md#experiment-design).
The following measurements include the solve and coefficient copy for
256 matrices on one B200. N is matrix order and K is the number of
right-hand sides. All three variants independently selected one warp
from 1, 2, 4 and 8. This first comparison uses default register allocation.

| Type | N | K | Baseline µs | Duplicated µs | Shared µs | Duplicated speedup | Shared speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 128 | 8 | 35.432 | 45.656 | 40.804 | 0.777× | 0.870× |
| FP32 | 95 | 8 | 30.556 | 29.056 | 28.036 | 1.053× | 1.088× |
| FP64 | 128 | 8 | 54.360 | 54.464 | 56.504 | 0.997× | 0.961× |
| FP32 | 128 | 1 | 20.932 | 20.924 | 20.880 | identical code | identical code |
| FP32 | 128 | 2 | 21.564 | 21.108 | 21.536 | 1.020× | 0.999× |
| FP64 | 95 | 2 | 19.616 | 18.816 | 19.260 | 1.039× | 1.020× |

The [timing driver](../../partial_pipeline_experiment.py) screens each
variant over seven shuffled rounds. It freezes choices before measuring
three additional inputs with 13 shuffled rounds of eight launches per
CUDA graph replay. The table gives medians of per-input medians. Speedups
use paired baseline/candidate times within each round and the same two
levels of medians. Allocation, compilation, tuning and validation are
outside timing. At the provider's four warps FP32 N=128 K=8 instead took
88.700, 83.084 and 91.432 µs, respectively.

## What the counters show

These [Nsight Compute measurements](profile/summary.json) cover the same
one-warp FP32 kernels with K=8. Each entry is the median of three profiled
launches, one per confirmation seed. The ICC column is the sum of
instruction-cache lookup misses reported by `sm__icc_requests_lookup_miss.sum`.
Fetch, long scoreboard and short scoreboard are the percentages of active
warp cycles reported for each stall reason. They include the copy branch.

| N | Variant | Text bytes | Registers/thread | Achieved occupancy | ICC misses | No instruction | Long scoreboard | Short scoreboard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | Baseline | 48,512 | 128 | 20.01% | 147,885 | 6.05% | 10.70% | 33.99% |
| 128 | Duplicated | 94,336 | 168 | 16.22% | 55,731 | 3.13% | 10.77% | 34.63% |
| 128 | Shared | 52,352 | 255 | 11.94% | 109,923 | 4.33% | 15.80% | 25.82% |
| 95 | Baseline | 49,792 | 154 | 15.19% | 50,962 | 4.32% | 9.99% | 28.46% |
| 95 | Duplicated | 92,928 | 199 | 11.62% | 43,891 | 5.14% | 10.25% | 21.15% |
| 95 | Shared | 52,096 | 202 | 11.67% | 48,963 | 4.71% | 10.62% | 22.63% |

The largest binary at N=128 had the fewest instruction-cache misses and
the lowest fraction of fetch stalls. Its runtime was the longest. Only
one loop version executes per solver. Static code size is a poor predictor
of the active instruction footprint here. Dynamic warp instructions at
N=128 were 14.82M, 15.15M and 15.49M respectively. The dramatic timing
changes below occur with the same machine code.

The [profiler driver](../../partial_pipeline_profile.py) verified cubin
hashes, launch dimensions, labels and register counts for 108 launches,
covering all six shapes at one and four warps. It used Nsight Compute
2026.3.1 with five application replays and eight identical warm launches
before each measured launch. Cache flushing and clock locking were off.
Short kernels and multiple replays make these diagnostic counters noisy.
All performance claims use separate CUDA event measurements.

## Changing only the grid

At one warp per block, Nsight Compute reports register limits of 16, 12
and 8 resident blocks per SM for FP32 N=128. Registers were the binding
resource in each case. With 148 SMs and eight solver blocks per matrix,
the upper bound on concurrently resident matrices is
`floor(148 × resident blocks per SM / 8)`. This counts solver blocks alone.
The extra copy blocks can compete for resources in the full launch.

The [sweep](../../partial_pipeline_sweep.py) reuses the exact compiled
one-warp kernels and launches prefixes of the 256 matrices. The full
launch keeps all copy programs. A second launch sets grid.y to eight,
so only the solver programs run. The solver never reads the copy output.
We randomized batch sizes and launch order and repeated the measurements
on three new inputs. Dashed lines in the chart mark the predicted limits
within the measured range. The N=128 baseline limit is 296.

![Elapsed time by number of matrices for full and solve-only launches](sweep.png)

| N | Variant | Resident blocks/SM | Matrices at limit | Full launch at limit → one more, µs | Solve alone at limit → one more, µs |
|---|---|---:|---:|---:|---:|
| 128 | Shared | 8 | 148 | 23.164 → 35.820 | 21.888 → 35.040 |
| 128 | Duplicated | 12 | 222 | 29.424 → 42.040 | 27.068 → 40.456 |
| 95 | Shared | 8 | 148 | 16.188 → 24.396 | 14.412 → 23.880 |
| 95 | Duplicated | 8 | 148 | 16.684 → 25.144 | 14.792 → 24.616 |
| 95 | Baseline | 12 | 222 | 20.664 → 28.700 | 18.776 → 27.336 |

At N=128 the shared variant won at 148 matrices, the duplicated variant
won at 222, and the baseline won at 223. At N=95 the baseline also
crossed a limit at 223. This explains why the shared loop could win at
256 after losing badly at 222. The timing jumps at each predicted boundary
persisted without the copy branch. This is strong evidence for the cost
of an additional wave of solver blocks. It does not isolate every effect
of register allocation, instruction scheduling or data locality.

## A register limit changes the baseline

As a follow-up control, we repeated the full one-warp launch at batch
256 with and without `maxnreg=128`, matching the default N=128 baseline
register count. This is a separate exploratory run on the sweep inputs.
The earlier `drf_prefetch_max_regs` option only estimates the cost of the
carried values. Here the limit applies to backend register allocation.

| N | Variant | Default µs | Capped µs | Local memory words/thread with cap |
|---|---|---:|---:|---:|
| 128 | Baseline | 35.224 | 35.428 | 0 |
| 128 | Duplicated | 45.616 | 41.596 | 26 |
| 128 | Shared | 40.716 | 49.208 | 82 |
| 95 | Baseline | 30.544 | 25.696 | 8 |
| 95 | Duplicated | 28.980 | 35.424 | 50 |
| 95 | Shared | 27.936 | 30.304 | 54 |

All six default builds here used zero local memory. The final column uses
Triton's [reported spill field](../../../../third_party/nvidia/backend/driver.c),
which is local allocation in 32-bit words per thread. It does not count
dynamic spill instructions. The cap helped the N=95 baseline enough to
beat both prefetch variants. At N=128 it helped the duplicated loop but
the baseline remained fastest.

**Next experiment.** Include the unmodified kernel, both prefetch layouts,
warp count and register limits in the same tuning search. Use the actual
launch grid and compiled resource usage to prioritize candidates. Test
on held-out grid sizes and other kernels before using a heuristic. The
solver-block counts here exploit knowledge of this workload for diagnosis.
The compiler pass has no such dependency.

## Verification and reproduction

All 288 main correctness checks, 12 singleton alias controls, 1,224 sweep
combinations and 36 register-control checks passed. The sweep also checks
untouched output rows past the prefix. The [compiler tests](lit.log)
passed 153 cases and the [Python tests](runtime.log) passed 459. The CUDA
tests include zero and one trip, overlapping pointers across iterations,
a store between two aliased reads, masks, volatile reads and atomics.

From the Triton root with the [recorded environment](environment.json),
GNU readelf, Nsight Compute and Matplotlib available, use a fresh path.

```bash
make
(cd build/cmake.* && ninja triton-opt && lit -j6 -v test/Triton/ test/TritonGPU/)
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
cd experiment_notes/semantic_candidate_experiments
python partial_pipeline_experiment.py --shared-body-study --output /tmp/panel-shared
python partial_pipeline_profile.py --study /tmp/panel-shared
MPLBACKEND=Agg python partial_pipeline_sweep.py --study /tmp/panel-shared
```

See the [timings](summary.json), [raw counters](profile/counters.csv),
[sweep medians](sweep.json), [register control](register_control.json),
[verification log](verification.log) and [216 TTIR, TTGIR and PTX files](code.tar.gz).
The six `f*.json.gz` files and two `sweep_*.json.gz` files hold the raw
timing samples and randomized orders.
