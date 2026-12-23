# Does separating scratch buffers reduce time spent waiting at barriers?

**Row indexing is the clearest win.** On a B200, all 36 paired profiles
showed less barrier waiting. Each warp saved about 49 wait cycles. The
same binaries ran about 1.5% faster in the [CUDA graph timings](../scratch_rename_final/README.md).

In batched matmul the change saved about 1.6 wait cycles per warp across
roughly 10,900 active cycles per warp. The median runtime regressed slightly.
In the LayerNorm gradient kernel all 36 profiles actually showed *more*
waiting after removing a barrier. This is a reason to keep
`TRITON_RENAME_SCRATCH` opt-in. No compiler behavior or tuning rule changed
for this study.

## Executed barriers and waiting

Each row is one shape. The first column of counts is the number of
`BAR` instructions executed by warps over the entire grid. The next column
is the median total CTA barrier wait divided by the number of warps launched.
The paired change uses the median percentage change within matched pairs.
Its range covers the 10th to 90th sample percentiles. Positive changes
mean more waiting.

| Kernel | Executed warp BAR instructions | Wait cycles per warp | Paired change | P10 to P90 | Pairs with less waiting | Earlier runtime result |
|---|---:|---:|---:|---:|---:|---|
| Row indexing | 3,680 → 3,040 | 306.4 → 257.7 | −15.9% | −16.6% to −14.9% | 36 / 36 | 1.5% faster |
| Bitmatrix metadata | 38,960 → 32,456 | 113.1 → 110.9 | −2.0% | −4.9% to +0.7% | 30 / 36 | Flat median |
| LayerNorm weight and bias gradients | 896 → 768 | 81.5 → 91.5 | +12.0% | +10.5% to +14.4% | 0 / 36 | 0.3% faster |
| Batched matmul | 16,000 → 15,000 | 172.7 → 171.0 | −0.9% | −2.5% to +0.5% | 30 / 36 | 0.5–0.8% slower |

Wait comes directly from `smsp__warps_issue_stalled_barrier.sum`. This
counts waiting for sibling warps at a block barrier. The separate
`membar` state tracks memory barriers. Warp waiting can overlap work by
other warps. Summing wait cycles across the GPU cannot tell us how many
nanoseconds a kernel will save.

## Why the results differ

| Kernel | Wait as a share of active warp-cycles | Cycles with instruction issue per active scheduler cycle |
|---|---:|---:|
| Row indexing | 8.64% → 7.44% | 37.56% → 38.19% |
| Bitmatrix metadata | 4.18% → 4.11% | 34.13% → 34.12% |
| LayerNorm gradients | 1.19% → 1.35% | 7.33% → 7.24% |
| Matmul | 1.58% → 1.56% | 19.92% → 19.89% |

### Row indexing

The four removed barriers each execute once per warp. The 160 warps
therefore execute exactly 640 fewer instructions. Barrier waiting falls
by a median of 7,834 warp-cycles per grid. Total active warp-cycles fall
by about 12,890 and the fraction of cycles with instruction issue increases.
The grid launches only 20 blocks across 148 SMs, so there is little other
block-level work to hide a delay.

### Bitmatrix metadata

In [stage one](../../../../python/triton_kernels/triton_kernels/tensor_details/bitmatrix.py#L78),
2,106 of 2,918 blocks only fill the output buffer. The other 812 blocks
take one of two scan paths. Each path runs twice. Removing one barrier in
811 blocks and two in one block saves `(811 + 2) × 2 × 4 = 6,504` warp
barriers. This matches the measured instruction count. A 16.7% drop in
executed barriers produces only a 2% reduction in waiting across the grid.

### Batched matmul

The compute loop is byte-identical. The first different instruction is
at offset `0x45a0` in the output stage. The baseline has a
`BAR.SYNC.DEFER_BLOCKING` at `0x48b0`, followed by 26 instructions before
the next shared store. Relocation removes this barrier and changes the
schedule of loads, arithmetic, conversions and stores. The 1,000 warps
each execute one fewer barrier out of 16.

The [instruction samples](samples.json) locate 2,701 of 2,961 baseline
barrier waits (91.2%) before the first changed instruction. Only four
were at the shared store at `0x4a60` following the removed barrier.
The largest remaining cluster in the changed region is a later shared
store, with 251 samples in each version. A deferred barrier can show
waiting at a later instruction. The samples indicate where the hardware
stopped issuing, without uniquely attributing a delay to one barrier.

The separate 18-pair counter run shows two other changes.

* Dispatch stalls rose in all 18 pairs by a median of 8.2 cycles per warp.
  These are cycles when an instruction is ready but the dispatcher holds
  it back. In the changed part of the output stage, dispatch stalls account
  for 401 of 13,194 samples before relocation and 539 of 13,267 after.
* Waiting for outstanding memory operations after exit rose in 17 of 18
  pairs by a median of 4.9 cycles per warp. Shared-load bank conflicts
  went down in nine of 18 pairs. There is no consistent increase there.

Both median penalties exceed the small barrier saving. They are plausible
contributors to the slowdown. Counter replays, overlapping warps and
variation in memory latency preclude adding these numbers to predict
elapsed time. The earlier timings cover only one of the 80 changed
matmul variants.

### LayerNorm gradients

The deleted barrier precedes the last shared store. In the baseline, just
18 of 1,432 sampled barrier waits were at that store. Elsewhere the machine
scheduler moved a remaining barrier from after four shuffles to after two.
A shuffle at `0x880` immediately following it in the new schedule accounts
for 245 of 1,602 barrier wait samples. This shift is consistent with the
increase in waiting recorded by the hardware counters.

Barrier waiting is still only about 1.3% of active warp-cycles. About 73%
of the baseline warp-cycles are spent waiting for memory dependencies
tracked by the long scoreboard. The small gain in independent graph
timings cannot be credited to less waiting at barriers.

## Implications for the compiler

Keep the default unchanged. A barrier can execute frequently and cost
almost nothing if independent instructions hide the synchronization.
The next test I would run is a controlled sweep of work per block and
grid size, measuring the distance between a deferred barrier and the
next dependent shared access alongside the stall counts. Check whether
that distance predicts benefit on held-out kernel definitions before
using it in a profitability rule.

## Evidence and limits

The [driver](../../scratch_profile.py) validated all eight cubin hashes
against the previous study. It checked results against PyTorch after
each profiled launch. The 36 pairs per kernel use three input seeds and
alternate launch order. The smaller counter group required three
application passes. The 18-pair breakdown took eight passes. The opcode
counts used one separate pass. Ratios involving multiple counters are
approximate for kernels this short. The principal comparison uses the
raw barrier count in warp-cycles divided by a fixed launch size.
The samples are an independent way to locate waits, with sampling noise.

[Counter summary](summary.json) · [Instruction samples](samples.json) ·
[Reproduction instructions and raw profiles](REPRODUCE.md)
