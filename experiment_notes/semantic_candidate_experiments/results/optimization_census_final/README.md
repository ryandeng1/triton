# Which Triton optimizations were blocked?

**Try separating small shared-memory temporaries used by consecutive reductions first.**
Across 79 benchmark and library kernel definitions, Triton inserted a block-wide
write-after-read barrier before a reduction in 22 definitions. Two LayerNorm
binaries show the mechanism directly. Both reductions use the same temporary
address. Giving them different addresses could avoid the middle barrier
without changing the synchronization inside either reduction. This requires
no frontend labels. The performance benefit is unmeasured.

The compiler now reports decisions when `TRITON_OPTIMIZATION_DIAGNOSTICS=1`.
No transformation or profitability rule was enabled or tuned for this study.

## Coverage

We replayed **5,761 distinct CUDA specializations from 118 source sites**
on the SM100 compiler pipeline. Each specialization combines TTIR, target
and compiler options. A site approximates a source definition using the
Python basename, line and kernel name. It is the best measure here of
whether an observation recurs in different code. Several sites can still
implement one algorithm.

| Source | Records before deduplication | Unique inputs added | Sites represented | Inputs with a recorded event |
|---|---:|---:|---:|---:|
| Archived TritonBench launches | 60 | 60 | 52 | 49 |
| Archived triton_kernels launches | 154 | 153 | 25 | 108 |
| triton_kernels compile-only sweep | 990 | 969 | 14 | 755 |
| Language compile-only sweep | 5,099 | 4,579 | 39 | 2,077 |
| Combined | 6,303 | 5,761 | 118 | 2,989 |

The first three rows cover **1,182 inputs at 79 sites** after merging
overlapping definitions. All findings below use these rows unless explicitly
marked. The language tests supply additional compiler coverage. A single
arithmetic test definition contributed 616 variants. Keeping that suite
separate prevents its parameter distribution from setting research priorities.

## What the passes observed

Each count includes an input or site once per observation. The last column
gives each site equal weight, averaging the fraction of its variants affected.
The denominators include sites where the pass had nothing to do. Rows overlap.

| Observation | Inputs of 1,182 | Sites of 79 | Mean across sites |
|---|---:|---:|---:|
| Block-wide write-after-read synchronization inserted | 653 | 43 | 47.4% |
| Same hazard before a reduction | 78 | 22 | 21.5% |
| Same hazard before a layout conversion | 495 | 18 | 15.4% |
| No dot or tensor-memory store to start the load search | 335 | 24 | 27.3% |
| Load width below the 32-bit asynchronous copy threshold | 172 | 5 | 4.2% |
| Distinct pointer arguments could alias in a proof query | 86 | 16 | 19.2% |
| Software pipeliner discarded a schedule on memory grounds | 21 | 3 | 2.4% |
| Warp partitioning discarded a schedule on memory grounds | 136 | 2 | 1.7% |
| Hoisting blocked by a pointer defined inside the loop | 638 | 45 | 53.4% |
| Hoisting blocked by unproven memory stability | 14 | 1 | 0.2% |
| Repeated same-pointer load survived ordinary CSE | 34 | 2 | 1.5% |
| Nested-loop fusion rejected because bounds varied | 1 | 1 | 1.3% |

A negative diagnostic identifies a failed check. Legal rewrites require
additional proofs. In particular, an address computed inside the loop may
genuinely change on every iteration. The very common loop-local pointer
observation provides little evidence for more aggressive load hoisting.

## 1. Separate temporary storage when reuse causes synchronization

Membar inserted 4,579 explicit barriers in this group. In 2,275 cases its
first sufficient reason was a block-wide write after a pending read. A
reduction, scan or layout conversion followed 1,324 of those insertions,
spread over 515 inputs at 31 sites. TritonBench alone supplied 19 inputs at
15 sites with this pattern. This makes it possible to test the idea outside
the operator library that supplied most of the parameter sweep.

The disassembly audit narrows the 78 inputs with a write-after-read barrier
before a reduction. Of those, 41 contained only one static reduction.
Another seven had multiple reductions in different regions. **30 inputs
at 17 sites** had at least two reductions in the same region. Only four
had exactly two reductions in a common region, one such insertion and
three static block barriers. These are the first four rows in the table
below. The fifth illustrates a more complex case with loops.

The [shared-memory allocator](../../../../lib/Analysis/Allocation.cpp)
normally treats each operation's temporary as live for that operation.
A subsequent reduction can therefore reuse its address. One warp may start
overwriting that address while another warp is still reading it.
[Membar](../../../../lib/Analysis/Membar.cpp) protects the physical overlap.

The recorded cubins for two four-warp LayerNorm forward kernels each used
16 bytes of shared memory. Filtering the disassembly to shared stores, loads
and block barriers gives the following order in both.

```text
STS  BAR.SYNC  LDS     BAR.SYNC     STS  BAR.SYNC  LDS
```

The first and last barriers connect the producers and consumers within
each reduction. The middle one protects reuse. The two stores in each
kernel target the same scratch address. The compiler reported one
`cta_war` before the second reduction.

| Archived input | Key prefix | Shared bytes | TTGIR reductions | WAR insertions before reductions | Static BAR.SYNC |
|---|---|---:|---:|---:|---:|
| LayerNorm forward row | `13706259ed89` | 16 | 2 | 1 | 3 |
| LayerNorm forward without bias | `767fe0187281` | 16 | 2 | 1 | 3 |
| Jagged softmax, variable length | `20db2f103074` | 64 | 2 | 1 | 3 |
| Jagged softmax, fixed bound | `fa4695dcee40` | 64 | 2 | 1 | 3 |
| Fused Jensen–Shannon divergence | `7913760b1ddb` | 64 | 15 | 15 | 30 |

**Proposed experiment.** Start with two scratch-backed reductions in a
single straight-line region. Give the buffers disjoint physical intervals
in the allocator and let the existing synchronization analysis recompute
the barriers. Keep publication, completion, iteration boundaries and
internal rendezvous intact. The current 128-byte alignment means that two
16-byte buffers at offsets 0 and 128 occupy at least 144 bytes. Check shared
memory, residency, generated barriers, correctness and runtime. Hold out
jagged softmax and loop-heavy examples when developing on LayerNorm.
One reduction in a loop can conflict with itself on the next iteration.
The counts above cannot establish how many barriers are removable.

## 2. Identify which failed proofs actually lost a pipeline

Of the 330 inputs with an initial schedule, 173 reached a multi-stage
expansion, 136 lost a schedule during warp partitioning, and 21 lost one
at the software pipeliner's memory check. These three input sets were
disjoint in this run. A single input can contain multiple loops, schedules
and both successful and unsuccessful expansion attempts. We counted a
schedule loss only when the compiler cleared an existing schedule. Another
22 inputs lost a warp specialization hint before a schedule existed.

* **Warp partitioning.** Of 136 discarded schedules, 135 were variants of
  `_p_matmul` and one was a different persistent matrix multiply with a
  descriptor store. In all 135, the first unhandled effect came from
  `llvm.intr.assume`. We reran just the proof stage on intermediate copies
  with those assumptions omitted after loop transforms. All 135 still
  failed. Descriptor stores stopped 126, possible aliasing between distinct
  arguments stopped five and unresolved pointer origins stopped four.
  Handling assumptions alone has little value here. A descriptor-aware
  memory proof would need to cover input and output footprints, ordering
  and compiler-generated protocols.
* **Software pipelining.** The independence query found a potential
  read/write alias between different arguments in 86 inputs at 16 sites.
  Only 21 inputs at three sites lost an existing schedule at this check.
  These were [reduction backward](../../../../python/triton_kernels/triton_kernels/reduce.py#L938)
  (15), [SwiGLU](../../../../python/triton_kernels/triton_kernels/swiglu_details/_swiglu.py#L79)
  (five) and persistent FP8 matrix multiply (one). All 15 reduction
  variants selected the mask load at line 962. A useful second experiment
  would prove disjoint accessed byte ranges for reads and writes where
  possible and use a guarded fallback for unknown overlaps. Cover broadcast
  strides, masks and in-place inputs. Distinct argument names alone give
  no safety guarantee.

The [controlled probe](probe.json.gz) also includes the 22 hint-only
variants. Over all 157 probes the second blockers were 145 descriptor
writes, seven distinct-argument conflicts and five unresolved origins.
The probe never generated or ran a modified kernel.

## 3. Separate scheduling policy from semantic opportunities

The default load search had no dot or tensor-memory store to start from
in 335 inputs. Of those, 299 inputs at eight sites had a single observed
unscheduled loop, no inferred latency and a successful no-store proof.
The forward reduction supplied 292 of those inputs. A non-dot scheduling
experiment could use jagged sums and LayerNorm weight gradients as separate
controls. These already passed the memory check. Verify trip counts before
timing, since a single trip offers no steady-state overlap.

Repeated same-pointer reads surviving ordinary common subexpression
elimination were confined to two sites. The [ragged metadata helper](../../../../python/triton_kernels/triton_kernels/tensor_details/ragged_tensor.py#L306)
loads the same masked address at lines 306 and 309. The first load specifies
a padding value and the second leaves masked lanes unspecified. This offers
a targeted reuse experiment if all active values are stable and the earlier
value is valid for every later active lane. Only two variants showed this
case. The other 32 inputs were persistent matrix multiplies. A missing
contract does not by itself imply that reuse is safe.

## Verification

All **5,761** paired replays with diagnostics on and off produced identical
printed IR both after TTGIR optimization and immediately after Membar.
The disabled runs emitted no decision records. Compared with the original
compiler caches, 4,639 optimized TTGIR modules matched with debug locations
included. The other 1,122 matched using the printer without debug locations
and location-derived SSA names. All 1,122 also reproduced their original
replay fingerprints with debug information on a second run.

The full compiler suite passed 307 tests with two unsupported plugin tests.
All 472 Python pipeliner and specialization tests passed. The archived
counts were independently reconstructed from the per-input records.

## How to read the diagnostics

* Load hoisting records actual moves and classifies direct remaining loads
  after the fixed point. An inner hoist can face a new outer-loop decision.
  Reuse candidates are nonvolatile loads from the same SSA pointer in one
  block after ordinary CSE, without a general address-equivalence search.
* Independence records the first failed check per query. A separate record
  names an unsupported operation. Checks run on unscheduled loops too.
  Initial scheduling and post-partition rescheduling have different labels.
* Synchronization records newly inserted explicit barriers and the first
  sufficient reason. Preexisting barriers, implicit rendezvous inside
  lowerings and backend waits have different accounting. Static instructions
  and compiler events do not measure dynamic execution frequency.

The study covers one target and a sample of test inputs. The compile-only
sweep used fake tensors, skipped unsupported cases and excluded the operator
top-k test module because this build lacks the profiler. The observations
give coverage and follow-up experiments. They do not estimate production
frequency or speedup.

See [reproduction instructions](REPRODUCE.md), [per-input records](decisions.json.gz),
[grouped counts](summary.json), [control comparison](verification.json)
and [original-cache and disassembly audit](audit.json).
