# Can Triton avoid barriers within the existing shared-memory budget?

**Yes, in kernels that already reserve enough space for a larger operation.**
On NVIDIA B200, separating neighboring temporaries removed 132 static
`BAR.SYNC` instructions across 91 of 1,182 benchmark and library variants.
Shared bytes stayed constant. The 91 variants came from just six of 79
source definitions, with 80 from one matmul definition. Row indexing ran
about 1.5% faster. The matmul shape we timed slowed down slightly.
Keep the experiment opt-in with `TRITON_RENAME_SCRATCH=1`.

## What the allocator can prove

Triton can reuse a temporary as soon as the earlier operation's logical
lifetime ends. On hardware, one warp might still be reading the old data
when another starts writing the next temporary. Reusing physical addresses
therefore requires a write-after-read barrier in some cases. Giving the
second operation disjoint addresses eliminates this specific dependency.

The [allocator](../../../../lib/Analysis/Allocation.cpp#L860) starts from
the usual placement. It looks for overlapping scratch buffers in the same
block, with internal synchronization and no intervening regions, barriers or
shared accesses. Eligible operations are reductions, scans, gathers and
layout conversions. It moves the later buffer into the first aligned hole
that fits within the original peak, respecting live buffers including
aliases, the earlier temporary and an already disjoint next temporary.
Explicit allocations stay in place.

The [NVIDIA barrier pass](../../../../third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/Membar.cpp#L38)
recomputes physical access footprints with the new offsets. It still decides
which barriers are needed, including at loop boundaries. The prototype
requires one function and one CTA per cluster. It skips calls, concurrent
regions, partitioned buffers and shared-memory accesses through the async
proxy. It requires no source annotations or changes to the profitability model.

### Two examples

* In [row indexing](../../../../python/triton_kernels/triton_kernels/reduce.py#L237),
  a gather already needs 2,048 bytes. One 64-byte scan moves to offset 1,024
  after a layout conversion. Three more move to offset 128 after 32-byte
  reductions. The full-sized gathers still reuse offset zero. Explicit
  barriers in the IR fall from 11 to 7 and machine barriers from 23 to 19.
* Both LayerNorm forward examples and both jagged softmax examples from
  the [original study](../optimization_census_final/README.md) stay unchanged.
  Their peaks are only 16 and 64 bytes respectively. A second aligned
  temporary would have to start at offset 128 or later. Even two 16-byte
  temporaries would need 144 bytes under this alignment rule.

## How often it applies

The [paired replay](../../scratch_census.py) used identical cached TTGIR and
options in both modes for each SM100 specialization. All 5,761 matched the
original shared-memory requirement. The only IR changes through the barrier
pass were in the 140 variants with relocated buffers. We compiled both
versions of each changed variant to cubin and counted `BAR.SYNC` in
`nvdisasm`. Every changed binary had fewer static barriers.

| Corpus | Changed variants | Changed definitions | Static barriers in changed binaries |
|---|---:|---:|---:|
| TritonBench | 1 / 60 | 1 / 52 | 7 → 6 |
| Library tests | 9 / 153 | 4 / 25 | 93 → 78 |
| Additional operator warmups | 81 / 969 | 3 / 14 | 1,146 → 1,030 |
| Benchmark and library combined | 91 / 1,182 | 6 / 79 | 1,246 → 1,114 |
| Language tests | 49 / 4,579 | 5 / 39 | 465 → 389 |
| All | 140 / 5,761 | 11 / 118 | 1,711 → 1,503 |

Definitions can appear in several suites. Specializations have no launch
frequency weights. The counts describe compiled code, and a barrier in a loop
can execute many times. In 183 variants the search found at least one pair
without aligned space. Some of these variants also had successful moves.

| Benchmark or library definition | Changed variants | Moves | Static barriers |
|---|---:|---:|---:|
| `_matmul` | 80 | 93 | 1,124 → 1,012 |
| `_bitmatrix_metadata_compute_stage1` | 3 | 6 | 30 → 21 |
| `_downcast_to_mxfp` | 3 | 3 | 41 → 38 |
| `_nvfp4_to_mxfp8_tile_kernel` | 3 | 3 | 21 → 18 |
| `_create_row_idxs` | 1 | 4 | 23 → 19 |
| `_layer_norm_bwd_dwdb` | 1 | 1 | 7 → 6 |

Of these 110 moves, 78 relocated layout conversions, 28 reductions and
four scans. Layout conversions therefore account for most of the opportunities
in this sample. The original reduction examples alone would have missed them.

## Measured performance

Each column under a seed gives median paired baseline time divided by
optimized time. Values above one favor relocation. We ran 100 alternating
pairs per kernel per process using CUDA graphs on one B200. The
[benchmark](../../scratch_benchmark.py) checks identical TTIR, distinct cache
keys and exact results against PyTorch. We timed one shape per kernel.

| Kernel | Static barriers | Shared bytes | Registers/thread | Max blocks/SM | [Seed 11](bench-11.json) | [Seed 22](bench-22.json) | [Seed 33](bench-33.json) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Row indexing | 23 → 19 | 2,048 | 43 | 5 | 1.0149 | 1.0150 | 1.0152 |
| Bitmatrix metadata | 10 → 7 | 2,048 | 36 → 38 | 12 | 1.0000 | 1.0000 | 1.0000 |
| LayerNorm weight and bias gradients | 7 → 6 | 512 | 40 | 12 | 1.0036 | 1.0039 | 1.0025 |
| Batched matmul | 8 → 7 | 104,448 | 239 | 2 | 0.9925 | 0.9952 | 0.9928 |

The [driver residency query](racecheck.json) used the same cubins as the
timed runs. The maximum number of resident blocks per SM stayed constant in
all four cases. None spilled. This is a resource limit. Row indexing launches
only 20 blocks on a 148-SM GPU, so the grid cannot fill the device.

Row indexing improved from about 2.60 to 2.56 microseconds. Its paired
10th percentile exceeded one in every run. For the other three cases the
10th to 90th percentile range included one in every run. Matmul's median
regressed consistently by about 0.5–0.8%. These four measurements cannot
establish the net effect across shapes or applications.

## Verification and decision

* The compiler suite passed 307 tests with two unsupported. The
  [regression cases](../../../../test/TritonNvidiaGPU/membar.mlir) cover
  available space, a tight peak, a still-live allocation and a repeated pass.
* All 94 [selected GPU tests](gpu_tests.txt) passed with relocation enabled
  on the initial prototype. We then hardened repeated barrier-pass execution.
  Replaying all 5,761 inputs before and after that change produced identical
  paired records, including the cubin hashes for each changed case.
* On the final build, Compute Sanitizer's [racecheck log](racecheck.log)
  reported zero hazards for the four benchmark cases in both modes. The
  sampled executions do not establish race freedom for every input.

**Keep the default unchanged.** Static barrier counts and unchanged
residency alone did not predict speedup. The next experiment should vary
grid size for row indexing and profile barrier stalls in the matmul case
before expanding the policy. Use independent kernel definitions to evaluate
any proposed decision rule.

See the [summary](summary.json), [paired records](pairs.json.gz),
[input and compiler hashes](environment.json) and
[reproduction instructions](REPRODUCE.md).
