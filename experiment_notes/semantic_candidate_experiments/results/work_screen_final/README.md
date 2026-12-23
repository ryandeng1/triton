# Which Triton optimizations have measurable headroom?

**Reusing repeated elements of one load is the best small compiler experiment from this screen.**
In a controlled test on NVIDIA B200, it sped up a one-row INT4 GEMM by 8.4%
and two generated GroupNorm variants by 3.0% and 4.3%. The evidence is narrow.
Two searches found the same four compiled variants at three source definitions
in a sample of 186. The much larger INT4 opportunity was choosing a different
algorithm for one row. No compiler pass, profitability rule or frontend
contract changed in this investigation.

[Per-definition counts](sites.csv) · [Summary and ratios](summary.json) ·
[Reproduction and raw files](REPRODUCE.md)

## How common are the candidates?

The starting point was the [compiler decision census](../optimization_census_final/README.md).
We excluded language tests and added generated kernels and external implementations.

| Source | Definitions | Compiled variants | Evidence |
|---|---:|---:|---|
| TritonBench | 52 | 60 | Archived launches |
| triton_kernels | 27 | 1,122 | Archived launches and compile-only tests |
| TorchInductor | 49 | 67 | 12 forward and backward workloads across 8 families |
| FlagGems, AITER, Liger, Transformer Engine | 58 | 58 | 28, 16, 12 and 2 standalone JIT definitions |
| Total | 186 | 1,307 | Baseline only |

The [Inductor capture](../work_inductor_final/summary.json) checked all 12
FP32 outputs and 24 input gradients against eager PyTorch. The operations
include attention, embeddings, normalization, upsampling, scatter, recurrent
arithmetic and losses. The [external sample](../work_external_final/README.md)
uses pinned bodies with explicit signatures and compile-time choices. We
compiled those kernels for SM100 without running their provider dispatch.
Some generated or library variants are tuning candidates. Each definition
counts once if **any** variant has the property. These are coverage counts.
Variants per definition vary greatly, and production launch frequencies and
time shares are unknown.

| Observation in a definition | Original 79 | External 58 | Inductor 49 | Total 186 |
|---|---:|---:|---:|---:|
| Selected integer arithmetic, compares or selects ≥25% of instructions | 63 | 50 | 31 | 144 |
| At least one predicated global load or store | 66 | 55 | 23 | 144 |
| Predicated global loads or stores ≥10% | 8 | 8 | 1 | 17 |
| Shared-memory loads or stores ≥10% | 7 | 0 | 2 | 9 |
| At least one 8- or 16-bit global load or store | 23 | 31 | 1 | 55 |
| Local memory instructions | 7 | 0 | 1 | 8 |
| Read/write independence unresolved across arguments | 16 | 11 | 6 | 33 |
| Load reuse rejected for lack of a contract, including padding cases | 2 | 2 | 4 | 8 |
| Hoisting blocked by unproven memory stability | 1 | 1 | 0 | 2 |
| Software pipeline rejected on memory grounds | 3 | 1 | 0 | 4 |
| Partition schedule cleared on memory grounds | 2 | 0 | 0 | 2 |

[The screen](../../work_screen.py) counts static non-NOP SASS instructions.
The integer group includes indexing, algorithmic arithmetic and moves.
Global operations here are ordinary LDG/STG, excluding asynchronous transfers.
Local instructions can have causes other than spills. The thresholds help
inspect generated code and have no role in compiler policy. The last five
rows use pass diagnostics. A failed query can occur without losing a
transformation. The 136 variants that lost partition schedules came from
only two definitions.

## Reusing one nonvolatile load

In the INT4 kernel, M equals one and the tile has 16 rows. The optimized IR
already broadcasts the same two sets of A pointers and their masks over all
16 rows. Each thread repeatedly reads the same two addresses. In GroupNorm,
several elements have the same channel index, hence the same scale or bias.
These examples require no user-provided alias information.

The [LLVM scan and disassembly notes](../work_inductor_final/loads.md)
found 97 variants with repeated inline load calls, 55 with adjacent matches,
and four with both adjacent matches and equal PTX and SASS load counts.
A [separate SASS scan](../../work_neighbors.py) across all 1,307 binaries
found the same four variants without requiring matching totals. It checks
identical predicates, opcodes and descriptor-based addresses up to five lines
apart and skips only a small set of intervening operations. See the
[offsets](neighbors.json.gz). Both filters miss some equivalent expressions,
including distant or reordered loads. Manual inspection confirmed repeats
in the four hits. The fourth is a pooling gradient with just two extra reads.

[The PTX experiment](../../work_broadcast.py) reassembled each control and
verified that the normalized instructions matched the archived binary. Within
each straight-line group it kept the first predicated load and copied its
result, including the padding value, to the other result registers.
The assembler remained free to reschedule and allocate registers.

| Kernel and reduction block | Extra scalar loads removed | Registers per thread | Control µs | Reuse µs | Speedup |
|---|---:|---:|---:|---:|---:|
| INT4 GEMM, K tile 256 | 30 per tile | 255 → 255 | 143.527 | 132.389 | 1.084× |
| GroupNorm + SiLU, 8,192 | 24 | 58 → 42 | 3.941 | 3.828 | 1.030× |
| GroupNorm + SiLU, 1,024 | 6 per loop body | 32 → 32 | 5.208 | 4.994 | 1.043× |

[Timings](broadcast.json) use 100 alternating rounds per seed. INT4
executed 32 K tiles. GroupNorm processed 8 × 64 × 32 × 32 FP32 inputs,
eight groups, with separate scale and bias. Both candidate configurations
were forced. Every changed output, including both normalization statistics,
matched its control exactly before and after capture. The INT4 reference
explicitly unpacked signed nibbles and used FP32 matmul. GroupNorm also
matched eager PyTorch within absolute and relative tolerances of 1e-5.
These are isolated kernel timings. Removing instructions does not imply an
equal reduction in DRAM traffic.

**Compiler direction.** Inspect [NVIDIA load lowering](../../../../third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp#L280)
and [tensor unpacking](../../../../lib/Conversion/TritonGPUToLLVM/Utility.cpp#L1098).
Layout deduplication can leave different logical elements computing the same
address. First establish where pointer, mask and padding equality become
visible, including SSA simplification after lowering. Prototype reuse only
within one ordinary, nonvolatile load and one thread, preserving access
width and cache semantics. Exclude atomics, volatile operations, differing
predicates or padding, and any intervening effects. Measure both the hits and
the cases the assembler already merges. Separate reads across a store need
an additional alias proof. Race freedom allows a program to write a location
it reads itself.

## What faster implementations do differently

### Packed INT4, one output row

A 16-row tile also computes 15 rows that the final store discards. For this
shape TritonBench launches only ten programs, one per 128 output columns.
A [Triton matrix-vector implementation](../../work_int4.py) distributes
columns across programs and reduces over K. It reads the **same packed
weights** as the tiled kernels. Its winning configuration launches 1,280
programs on the first shape. That changes parallelism, data movement and
arithmetic together. The PTX edit isolates the smaller load-reuse opportunity.

| K × N, M = 1 | TritonBench config 1 µs | Config 2 µs | Triton vector µs | PyTorch ATen packed µs |
|---|---:|---:|---:|---:|
| 8,192 × 1,280, tuning shape | 143.445 | 289.767 | **5.025** | 6.934 |
| 1,024 × 8,192 | 19.521 | 40.346 | 5.591 | **4.289** |
| 8,192 × 7,168 | 143.754 | 292.146 | 19.153 | **17.882** |
| 3,584 × 8,192 | 63.896 | 130.353 | 10.951 | **9.477** |

[All four one-row shapes](int4.json) are from the TritonBench INT4 operator.
Both supplied configurations were measured. We tried 12 vector configurations
on the first shape with seed 1, then froze one column per program and 128
packed bytes per iteration on every shape. Speedups over config 1 ranged
from 3.49× to 28.55× for the vector kernel and 4.55× to 20.69× for ATen.
ATen won all three held-out shapes. The order on the tuning shape alone
would have led to a different conclusion.

Both sides start with prepared weights. ATen's
`_weight_int4pack_mm` uses a different packed representation, group size
32, unit scales and zero offsets, with packing outside timing. We checked
each result against the same unpacked reference with zero tolerance.
Activations are BF16 integers from −3 to 3 and weights cover signed INT4.
These inputs make exact comparison possible. Changing the reduction order
can change rounding for general inputs. A compiler would have to preserve
the allowed dot precision, the contributions to every live output and all
side effects before making such a transformation.

**How often could the compiler see this?** Of 204 variants at 24 definitions
with a plain `tt.dot`, only this INT4 variant matched a narrow
[TTIR search](../../work_neighbors.py) for a load directly feeding the
dot from pointers broadcast along the left operand's rows or the right
operand's columns. It follows an optional loop initializer. It misses casts,
alternate address expressions, runtime-only sizes and descriptor operations.
It cannot prove that the update preserves the broadcast or that output rows
are dead. Both were checked directly here. Sample real decode and small-batch
launches before generalizing this result.

### Dense FP16 and normalization

In the [nine matched cases](../work_comparison_final/README.md), PyTorch
won all three square GEMMs against the best of eight Triton tutorial
configurations. TritonBench won all six softmax and LayerNorm comparisons
against native PyTorch for 4,096 rows of width 1,024, 2,048 or 4,096.

The [follow-up GEMM experiment](gemm.json) disabled PyTorch's reduced-precision
FP16 reductions. All variants used the same contiguous row-major tensors.
The descriptor variants use a [separate Triton kernel](../../work_gemm.py)
with six configurations per shape for each thread-block count. We checked
the PTX tensor instruction scope. The library columns compare
`triton_kernels.matmul` defaults with split-K disabled.

| M = N = K | Triton pointer µs | Descriptor 1 CTA µs | Descriptor 2 CTAs µs | Library µs | Unsplit µs | PyTorch µs |
|---|---:|---:|---:|---:|---:|---:|
| 512 | 3.838 | 4.294 | 5.507 | 10.057 | 7.643 | 2.227 |
| 1,024 | 7.703 | 5.980 | 7.150 | 13.242 | 10.636 | 3.739 |
| 2,048 | 17.013 | 13.398 | 14.609 | 17.396 | 17.404 | 11.975 |

[Nsight Compute counters](match.csv.gz) showed PyTorch using two-block
tensor instructions on all three shapes. The pointer baseline used HMMA at
512 and one-block tensor instructions on the larger shapes. At 2,048 the
median warp instruction counts were 525,012 for PyTorch and 3,647,104 for
the pointer baseline. These instructions perform different amounts of work.

Triton's [two-CTA eligibility checks](../../../../lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp#L673)
require compatible descriptors, layouts and synchronization across the
pair. Race freedom alone cannot establish that protocol. Forcing a two-block
implementation was slower than the best one-block descriptor variant at
every size in our sweep. Tile size, warp count and memory path also vary.
Disabling split-K avoided a second kernel at 512 and 1,024 and improved
latency. It also changed parallelism and intermediate writes. At 2,048 both
library modes produced the same grid and binary. These controls leave the
precise source of the remaining PyTorch advantage open.

## Do more runtime facts help?

- **Known integers.** We substituted the first recorded signed integer
  arguments into optimized TTIR bodies. [122 paired compilations](scalars.json.gz)
  at 60 definitions reproduced their baseline instruction sequences. Of 213
  inputs, 48 had non-flat signatures, 32 had no used integer and 11 lacked
  a single entry. Static instruction counts fell in 114 pairs, rose in
  seven and tied in one. In 74 pairs across 35 definitions they fell at
  least 10%. The median of per-definition median reductions was 11.9%.
  This experiment includes sizes, strides and other integers. No guard,
  extra code cache entries or dispatch overhead were modeled.
- **Live check.** In a separate [nine-case run](live.json) we made integer
  arguments compile-time constants on temporary copies of the JIT functions.
  All nine binaries got smaller. Median paired speedups by seed ranged from
  0.983× to 1.030×. For 1,024 GEMM the static count fell from 687 to 574,
  yet [executed warp instructions](controls.csv.gz) increased from
  1,507,968 to 1,542,272. The static savings alone give little reason to
  introduce widespread versioning.
- **Base alignment.** Assuming 16-byte alignment of all entry pointers left
  40 of 58 [external instruction sequences](aligned.json.gz) identical.
  Only seven had fewer ordinary global memory instructions. Nine had fewer
  instructions overall and eight had more. These are compile-only controls.
  Production callers can already specialize some of these facts.

## Measurement and verification

The GPU runs used a B200, PyTorch 2.14.1+cu130 and the local Triton 3.9.0
build. Timings exclude compilation, input preparation and host dispatch.
Each CUDA graph contains 32 calls reusing warm buffers. Tables give the
median of three per-seed medians. Speedups use the median of within-round
time ratios per seed and then the median across seeds 11, 22 and 33.
The multi-implementation comparisons use 60 rotating rounds per seed.
The shorter initial comparison used 40 paired rounds. Counter collection
was separate from timing and used kernel replay.

[Offline scoring](../../work_report.py) checks the indexed TTIR and cubin
hashes, baseline instructions for the controlled changes, timing records
and profile groups. The [original](original.json.gz) diagnostic traces
inherit the [replay checks](../optimization_census_final/README.md#verification).
All 67 [Inductor](inductor.json.gz) TTGIR replays matched including locations.
Five of 58 [external](external.json.gz) replays in each alignment mode
differed with debug information. All five matched in each mode after printing
without locations and location-derived names. The records retain the raw
match flags. The measurements are specific to these samples and this GPU.
