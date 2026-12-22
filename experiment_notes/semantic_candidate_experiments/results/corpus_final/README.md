# Does the prefetch profitability rule transfer to other kernels?

**Keep the selector opt-in.** On one B200 the frozen static rule lost throughput
on average in two runs. Timing the surviving candidates recovered a small gain,
concentrated in one LU implementation. A broader census found no change in any
of 214 probed binaries. Coverage and compile cost are the first obstacles to
default use.

The [protocol](protocol.json) holds the original model, controls and scoring
rules fixed. The [selector](../../../../python/triton/experimental/semantic_contracts/prefetch.py)
and native compiler binary match the [development study](../participation_final/environment.json).
Triangular solve and RWKV were excluded. We separated ordinary provider runs
from a targeted search for new kernels that the pass can transform. No compiler
code, model parameters or frontend annotations were changed for this study.

## Performance on new upstream kernels

All speeds are relative to the same launch with prefetch disabled. Each family
has equal weight in the final row. The first run used a cold compilation cache.
The repeat used fresh processes and the same inputs and binaries with a warm
disk cache. It checks measurement stability. It adds no independent kernels.

| Family | Timed configs | Static | Static repeat | Filter + timing | Filter + timing repeat | Best observed, first run |
|---|---:|---:|---:|---:|---:|---:|
| FlagGems LU pivots | 18 | 1.003× | 1.012× | 1.022× | 1.022× | 1.025× |
| SGLang GroupNorm + SiLU apply | 14 | 0.965× | 0.963× | 1.000× | 1.000× | 1.003× |
| SGLang rotary embedding | 20 | 1.000× | 1.000× | 1.000× | 1.000× | 1.001× |
| **Family-balanced** | **52** | **0.989×** | **0.992×** | **1.007×** | **1.007×** | **1.010×** |

The [primary results](upstream/summary.json) and [repeat](repeat_upstream/summary.json)
cover 54 configurations of four unmodified JIT bodies. Two multi-group controls
produced only a baseline and are excluded from speedups. The 52 remaining
configurations each had both prefetch layouts. Only 29 had provable positive
lookahead. The static rule selected prefetch 19 times, with **seven losses
above 2%** in each run. The timing screen chose prefetch eight times, then
nine, with no losses above 2%. Six pilot decisions changed between runs.
Across the 29 known opportunities, the first run averaged 0.983× static and
1.012× screened with equal weight for the two represented families.

* [LU pivoting](../../corpus_pivots.py) consists of two related in-place
  kernels. Every screened gain above 2% came from the FP64 matrix-power
  helper. In the first run its nine configurations averaged 1.046× screened.
  The nine FP32 factorization cases averaged 0.998×. Counting them as one
  family prevents these similar implementations from taking two votes.
* [GroupNorm](../../corpus_external.py) uses the original statistics and
  finalization kernels for setup. We time the final apply stage. The worst
  static choice was FP32, batch 2, 1,280 channels, 16×16 pixels. All three
  variants fit in one wave. The shared loop used 124 registers per thread
  versus 62 for baseline. It took 4.40 µs versus 3.63 µs, or 0.824×.
* [Rotary embedding](../../corpus_rotary.py) covers four shapes and all five
  provider configurations. The selector cannot resolve the computed loop
  bound `head_size // 2` and keeps baseline for all 20. Nine configurations
  have just one trip. No variant gained over 2% in either run. On SGLang,
  the project absent from the original study, the two families together
  averaged 0.982× static and 1.000× screened in the first run.

These are isolated kernel timings. A provider may autotune a different
configuration, and improvements to a stage need not materially affect a whole
operator. The data cannot establish a general speedup across projects or GPUs.

## What the filter predicts

![Paired speedups for equal and extra waves in upstream and constructed kernels](wave_predictions.png)

All 21 new extra-wave variants with known lookahead came from GroupNorm.
They delivered **0.325× to 0.768×** in the first run and all lost again in
the repeat. This extends the original 34 observations in triangular solve
to a second family. The 37 equal-wave variants ranged from 0.723× to 1.135×.
Only 11 gained over 2% and 12 lost over 2%. Equal wave counts are insufficient
evidence to select prefetch.

| First run, including baseline | Kept out of 156 | Retained fastest | Within 2% of best | Pilot GPU time |
|---|---:|---:|---:|---:|
| Participant waves | 89 | 47/52 | 51/52 | 14.45 ms |
| Whole-grid waves | 89 | 47/52 | 51/52 | 14.45 ms |
| Earlier LICM heuristic | 89 | 47/52 | 51/52 | 14.45 ms |
| Random, matched per-case budget, expectation | 89 | 47/52 | 51/52 | 14.66 ms |
| Keep all | 156 | 52/52 | 52/52 | 69.59 ms |

The three analytic rules made identical choices here. Every upstream loop
we timed was top-level. The matched random control also tied on retention.
Most lists contained either all three variants or baseline alone, so there
was little room for randomization. Within the 29 known opportunities the
filter kept the best in all 29. The only miss above 2% overall was a batch-one
GroupNorm launch with no peer. The guarded binary ran its fallback path at
1.049×. That gain cannot be attributed to moving reads earlier.

The pilot costs are estimates from the same seven shuffled rounds, omitting
singletons. Screening everything reached 1.008× family-balanced in the first
run. Pruning cuts estimated pilot device time by 79%, but the selector still
builds candidates to measure residency. Across 27 unique base binaries the
cold compiler spent 6.94 s compiling baselines and 16.97 s compiling the 50
distinct alternatives retained for evaluation. This excludes two unsuccessful
probes and setup kernels. Total wall time to build all 54 plans was 24.99 s.
Screening costs and compilation are excluded from the reported speedups.

## A counterexample with partial participation

The [constructed workload](../../corpus_stress.py) has two groups applying
an affine map and six other groups copying either zero or a full tile. It
holds the binary, launch grid and inferred decision fixed within each pair.
It is scored [separately](stress/summary.json) from upstream kernels.

The rules chose different variants on eight of 20 launches. Counting loop
participants kept the fastest in 18/20, versus 8/20 counting the whole grid.
The participant rule kept 42 of 60 candidates, the whole-grid rule 26.
A matched random shortlist retained 17/20 in expectation. Static participant
selection reached 1.023× versus 1.014× for the grid rule. Screening the
participant shortlist reached 1.077×.

At grid (512, 8, 1), 1,024 programs enter the loop. The shared body reduces
capacity from 2,072 to 592 resident programs, changing one predicted wave
to two. With zero copy traffic the discarded shared body **won by 1.062×**
in both the [first run](stress/summary.json) and [repeat](repeat_stress/summary.json).
It won on every confirmation seed. With full copy traffic the same binary
reached only 1.014× and 1.006×. This is a concrete exception to hard rejection
and a reason to measure some rejected candidates in future evaluations.

## Breadth and cold compilation cost

The [TritonBench run](operators/summary.json) exercised 28 operators, including
attention, GEMM, reductions, normalization, jagged tensors and losses. The
[triton_kernels run](tests/summary.json) sampled six test modules, including
matrix multiplication, low-precision conversion, reduction and compaction.
Several tests only inspect metadata or run CPU code.

| Suite | Workloads reaching a GPU launch | Distinct source bodies probed | Specializations probed | With a TTIR for loop | Different cubin |
|---|---:|---:|---:|---:|---:|
| TritonBench | 61 | 52 | 60 | 46 | 0 |
| triton_kernels | 115 | 30 | 154 | 61 | 0 |
| Total | 176 | 82 | 214 | 107 | 0 |

A source body is a hash of the JIT function text. A specialization is the
compiler's cache key. Neither count estimates independent algorithm families.
We saw 229 specializations and excluded ten Gluon sanitizer helpers and five
instrumented launches. TritonBench ran 61 of 68 provider cases. Six GEMM
providers failed due to shared memory, compilation or unsupported arguments,
and one attention provider required a missing compiler knob. Failures are
recorded in the [provider manifest](operators/capture.json.gz). TritonBench
execution here checks launchability. It does not compare results with reference
implementations. Upstream pytest reported 202 passed and five skipped, with
10,787 other parameterizations deselected. The optional profiler needed to
collect the top-k module was unavailable.

The compiler listener recorded **292.5 s** for the 214 distinct cold baseline
compilations and **293.3 s** for the additional prefetch probes, summed across
the two processes. These are compiler durations on this host, with some
concurrent work, excluding dispatch and GPU execution. Every probe produced
the same cubin as baseline. None emitted participation metadata, so the
selector stops before compiling the shared body. An opt-in caller that probes
every specialization would pay a substantial cost even when execution never
changes. A cheap way to reject ineligible kernels during normal lowering
would matter before enabling this policy broadly.

## Where coverage stops

Immediately before the native pass, the [operator diagnostics](operators/diagnostics.json.gz)
and [test diagnostics](tests/diagnostics.json.gz) gave these mutually exclusive
counts in order of classification.

| Structural check | TritonBench | triton_kernels | Total |
|---|---:|---:|---:|
| No `scf.for` | 14 | 93 | 107 |
| Multiple loops | 18 | 16 | 34 |
| Single loop with loop-carried results | 25 | 38 | 63 |
| Fewer than two ordinary reads in the single remaining loop | 2 | 7 | 9 |
| Reached the remaining eligibility checks | 1 | 0 | 1 |

The last case was Liger's Jensen–Shannon divergence kernel. Both inputs are
indexed by the row program ID. Three multi-loop normalization kernels have
a final loop with at least two ordinary loads and a store. A promising next
experiment is to reason about a single target loop in the presence of other
loops, preserving the race-freedom proof across the whole function. Check
multi-trip inputs before investing in that change.

For now, leave the trial-free selector disabled by default. First expose a
cheap eligibility result during baseline compilation. Then test whether
occupancy-based pruning helps at a fixed timing budget on new projects and
another GPU architecture. These measured families are now regression data.
Reserve unseen families for evaluating any subsequent change to the rules.

See the [commands, measurement method and artifact guide](REPRODUCE.md).
