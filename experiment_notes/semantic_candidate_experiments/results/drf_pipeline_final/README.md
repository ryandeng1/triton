# Inferring independence for software pipelining

Both head loops in the unchanged FlagGems rotary embedding kernel can
prefetch input tiles without argument annotations. The main speedup comes
from enabling a deeper pipeline. On these dense rows, testing for overlap
directly costs about as much as using data-race freedom (DRF).

## Results on one NVIDIA B200

Each row includes the query and key loops, 32 query heads, 8 key heads and
128 elements per head. Times are microseconds per device invocation. Each
family independently chose its launch. All selected pipelines used four stages.

| Tokens and type | Baseline | Interval guard | DRF guard | Explicit alias groups |
| --- | ---: | ---: | ---: | ---: |
| 128 FP32 | 8.151 | 4.710 (1.741×) | 4.660 (1.759×) | 4.433 (1.843×) |
| 1024 BF16 | 9.011 | 5.718 (1.579×) | 5.702 (1.585×) | 5.887 (1.533×) |

The FP32 selections used 8, 1, 2 and 2 warps in table order. BF16 used
4, 1, 1 and 1. Holding the schedule fixed at the DRF choice, the paired
interval-to-DRF time ratio was 1.012× for FP32 and 1.002× for BF16. The
BF16 ratios spanned 0.996–1.005 across seeds. The fixed alias-only control
produced the baseline cubin for both shapes.

Both selected guarded variants contain two conditional branches and 16
static asynchronous copy operations in TTGIR, including the prologues.
They use 3072 bytes of shared memory for FP32 and 1536 bytes for BF16,
with no spills. A depth request can still yield no pipeline. For example,
BF16 at four or eight warps generated no async copies for the DRF variants.

## What the compiler discovers

The [matcher and guard](../../../../lib/Dialect/TritonGPU/Transforms/Pipeliner/DensePipeline.cpp)
inspect address expressions, masks, effects and loop bounds. They receive
no kernel name, argument positions, alias groups or shape list. The
compiler implements a specific inference rule. It assumes DRF only when
explicitly requested and does not verify race freedom.

Let program `p` read every byte of a row starting at `X + p*S` and write
every byte of another row starting at `Y + p*S`, each of size `S` bytes.
The runtime checks require tightly packed tiles and rows on both sides.
All extra loads must stay within the same input tile, including the
rotated column indices in this kernel.

- **Interval guard.** Equal row strides cancel in the difference between
  addresses. The compiler checks that the unsigned distance between the
  two bases is at least `S`. This also works for a single program.
- **DRF guard.** Require two or more programs along x and unequal bases.
  Same-program overlap would imply `0 < |X-Y| < S`. If `X < Y`,
  program 0's store overlaps program 1's read. For `X > Y`, program 1's
  store overlaps program 0's read. Both contradict race freedom because
  these programs have no operation that orders their accesses.

This establishes independence for the particular loop. The compiler adds
no function-wide alias information. Both guards assume valid flat global
addresses without multiple virtual mappings of the same physical bytes.
Equal pointers, gaps and unsupported strides keep the sequential loop.
A shifted view can carry a real recurrence even with distinct pointers
when there is only one program or adjacent rows have padding.

The current rule handles straight-line, constant-trip loops over rank-one
tiles of 16- or 32-bit elements with one dense store, at least one dense
read and a single input base. It accepts the additional signed-remainder
rotation only when the index is provably in range. It requires one CTA
per program and excludes nested control flow, volatile accesses, atomics,
barriers, external calls and explicit source schedules. Assignment of a
provisional schedule never supplies a proof. The pipeliner rechecks the
IR before cloning the sequential fallback and lowering the guarded branch.

The [coverage controls](coverage.json) produced unchanged cubins under
both policies at all four configurations for each of interleaved D64
rotary, masked D96 rotary and AITER recurrent T500/D60. The recurrent loop
carries state, uses multiple inputs and indexes tiles across grid axes.
It needs a separate dependence analysis. These controls received correctness
checks only. No speedup is claimed for them.

## Use and reproduction

The [CUDA options](../../../../third_party/nvidia/backend/compiler.py)
default to zero stages. A request accepts 2, 3 or 4 stages and cannot be
combined with `contract_pipeline_stages`. Only the second launch below
assumes race freedom. Choose one for a given invocation.

```python
kernel[grid](*args, dense_pipeline_stages=4)
kernel[grid](*args, dense_pipeline_stages=4, dense_pipeline_guard="drf")
```

From the Triton checkout, use a built local environment and a new output
directory. The measured build used Triton 3.9.0, CUDA 13.0 and PyTorch
2.14.1+cu130 with the local compiler in place of its declared Triton 3.8
dependency.

```bash
make
python experiment_notes/semantic_candidate_experiments/drf_pipeline_experiment.py --output /tmp/rotary-new
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
(cd build/cmake.* && ninja triton-opt && lit -j6 -v test/Triton/ test/TritonGPU/)
```

The [driver](../../drf_pipeline_experiment.py) uses the pinned FlagGems body
with provider decorators removed. It verifies that ordinary launch depths
1–4 produce identical baseline cubins at each of 1, 2, 4 and 8 warps. It
screens 44 variants per shape, including depths 2–4 for each pipeline
family and alias-only controls. The unannotated variants have identical
TTIR at a given warp count. Only the explicit contract comparison receives
host-checked alias groups. Other experimental optimizations are disabled.
The six selected unannotated cubins also matched recompilation with the
ordinary backend defaults and the indicated warp and guard settings.

Nine shuffled screening rounds on one seed freeze the choices before
three fresh confirmation seeds. Each confirmation uses 15 shuffled rounds
of CUDA graphs, 32 calls per replay, sharing physical buffers. Reported
times are medians of per-seed medians. Speedups are medians of per-seed
paired ratios, so they can differ slightly from ratios of the displayed
times. Measurements exclude compilation, tuning, allocation and host
dispatch. They describe this kernel on one GPU, without a comparison to
an end-to-end model or the fastest available provider.

All 352 validations passed FP64 reference tolerances, output guard and
input preservation checks. Both outputs matched the corresponding baseline
bitwise in every validation. [435 Python tests](runtime.log) and
[153 compiler tests](lit.log) passed, including overlapping and zero-stride
views, escaped column indices, volatile loads and a stale schedule marker.

[Environment and source hashes](environment.json), [summary](summary.json),
[selected TTGIR](code/), [verification log](verification.log) and the
compressed per-shape JSON files retain the selections, raw samples, order,
resource counts and validation results.
