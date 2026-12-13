# Loop dependence analysis for Triton

This experiment asks which loads a compiler can issue early when a loop **both reads and writes the same buffer**. The implementation is opt-in and targets CUDA. The original kernel source stays unchanged.

## What the compiler proves

In [FLA HGRN](https://github.com/fla-org/flash-linear-attention/blob/16438fee005d896c6a85c23d367c2f5719b63af6/fla/ops/hgrn/chunk.py#L52-L125), each iteration corrects a different chunk of a partial output. Reading the current chunk can happen early. Reading the previous chunk's last row must wait for that chunk's correction. A single alias classification for the buffer cannot distinguish these two reads.

The [launch helper](../../python/triton/experimental/loop_dependence.py) groups overlapping backing storage, including views, and supplies grid dimensions, available element counts and exact runtime i32 values. The [analysis](../../lib/Dialect/TritonGPU/Transforms/Pipeliner/LoopDependence.cpp) derives address and mask constraints from TritonGPU IR. It uses MLIR's Presburger solver to ask whether two distinct active combinations of program ID, iteration and tensor coordinates can write the same element. It also checks integer overflow and storage bounds. A possible collision or an incomplete proof blocks the optimization that needs it.

The pass runs during [latency assignment](../../lib/Dialect/TritonGPU/Transforms/Pipeliner/AssignLatencies.cpp). It handles three patterns.

* **Independent loads.** For eligible flat loops with a CTA barrier, group reads from read-only storage and proven independent current tiles across up to 16 iterations. The current tile must match the sole store's pointer and mask. Preserve the carry reads, barriers, updates and tail in order.
* **Saved rows.** In [FlagGems CTC](https://github.com/FlagOpen/FlagGems/blob/3f1f896fd90f5db42d167d64fcb9691326071bc2/src/flag_gems/ops/ctc_loss.py#L69-L189), identify the producer of each predecessor read. Carry the FP32 row through the loop in SSA, gather shifted neighbors and keep every saved row for backward. Hoist invariant target reads when the loop must execute.
* **Private tiles.** In [FlagGems orgqr](https://github.com/FlagOpen/FlagGems/blob/65222e1cd9bc25183206450f0b88662027ab7498/src/flag_gems/ops/orgqr.py#L24-L70), prove that one program owns a tile and no other access observes the intermediate stores. Carry the tile in SSA, write the final value once and let Triton's existing pipeline stage the remaining inputs.

Increasing `num_stages` alone supplies no evidence about these dependences. The grouping factor controls how many iterations' ordinary reads to issue together. It is independent of pipeline depth. Explicit loop stage hints are preserved. The analysis makes no general race-freedom assumption.

## Try it

Use a development build of this tree with PyTorch and a CUDA device. Set `TRITON_EXPERIMENT_PIPELINE_ALL=auto.4` before starting Python. For a plain `@triton.jit` kernel, supply a fixed tuple grid and every positional argument, including constexprs.

```python
from triton.experimental.loop_dependence import launch

compiled = launch(kernel, grid, *args, num_warps=4, num_stages=3)
print(compiled.asm["ttgir"])
```

Unset the variable to use stock Triton. `auto.N` accepts 1 through 16. Use a launch depth above one. With `auto.1`, independent reads can still move across a barrier. The helper uses private JIT APIs and specializes on launch facts, which can increase compilation and dispatch costs.

Use valid, stable, ordinary CUDA allocations on the current device, one CTA per program and nonnegative trip counts. Exclude alternative virtual mappings, external writers and hidden synchronization between programs. Call the helper again for **every new binding**, including changes to views, scalar arguments or the grid. The returned object is for inspection. Replaying a captured graph requires unchanged addresses and specialization facts.

From the Triton root, run `make dev-install` for initial setup if needed. The [IR regressions](../../test/TritonGPU/pipeline-assign-latencies.mlir) check accepted and rejected patterns. The [CUDA regression](../../python/test/unit/language/test_pipeliner.py) changes a read-only input to an overlapping view and checks both output values and load placement.

```bash
make
(
    cd build/cmake.*
    ninja triton-opt
    lit -v test/TritonGPU/pipeline-assign-latencies.mlir
)
python -m pytest -s --tb=short python/test/unit/language/test_pipeliner.py::test_loop_dependence_rebind_views
```

The in-tree build passed all 139 tests under `test/TritonGPU` and all 38 tests in `test_pipeliner.py`. A separate B200 check used the in-tree helper and compiler with `auto.4` on each of the 20 kernel cases below. Outputs matched stock byte for byte on seed 817033. This check used the original study harness and did not repeat the tuning sweeps.

## Earlier measurements on one NVIDIA B200

The studies used Triton base `867957ed204083a428aab626cad43e2d9e79a2b0` and PyTorch 2.15.0+cu132. Both sides used the same upstream kernel bodies. CUDA graph timings exclude Python, allocation, launch checks, compilation and tuning. The results cover selected forward workloads. They do not measure backward, full training steps or complete models.

### [Operator results](operator.csv)

Both sides tuned launch parameters. The ranges span shapes. The examples include all listed GPU work in microseconds.

| GPU work | Shapes | Speedup over tuned stock | Example | Stock → optimized |
|---|---:|---:|---|---:|
| CTC training forward with input conversion, saved states and reductions | 4 | 1.23–2.33× | BF16 T1024 | 931.58 → 400.07 |
| HGRN forward with both kernels and final state | 5 | 1.013–1.312× | FP32 B4 T9216 D256 | 147.50 → 112.42 |
| orgqr packing and Q construction | 4 | 1.26–1.91× | FP32 B128 M128 N64 | 69.60 → 36.45 |

All 2,824 screened configurations across these studies passed output checks. The studies ran during development. HGRN specialized correction strides and time on both sides. For the long example, correction alone took 64.00 µs on stock, 60.42 µs with only read-only grouping and 30.21 µs with the tile proof. The orgqr sweep used a checked ownership certificate. The final inferred proof produced identical executable instructions for all four winners.

### [Individual kernel results](kernels.csv)

The integrated compiler ran 20 cases with the same stock-selected launch parameters on both sides. All outputs matched byte for byte. The CTC kernel excludes conversion and reduction, HGRN covers only correction, and orgqr excludes packing. The other cases measure [NeMo RNN-T](https://github.com/NVIDIA/NeMo/blob/34ab25ab6b8f204c93ca89a0517b5c14d40a6a42/nemo/collections/asr/parts/turbo_transducer/rnnt_loss_triton.py#L33-L125) and [Whisper DTW](https://github.com/openai/whisper/blob/86098128c0b4f24f0e2aa2994de830614b474227/whisper/triton_ops.py#L13-L40) forward kernels.

* `fixed_*` compares stock to `auto.4`. Wide HGRN fell to 0.86× and a small orgqr case to 0.96×.
* `screened_*` compares stock to a choice made offline among stock and factors 1, 2, 4, 8 and 16. The harness required at least a 2% time reduction on a separate input. It retained stock for three cases (`winner=0`). The compiler has no automatic cost model. After orgqr tile promotion the group factor has no effect.
* The studies interleaved frozen configurations in randomized order on three held-out seeds. Times are medians of seed medians. Speedups are medians of paired per-round ratios within each seed and then across seeds. The minimum and maximum columns show the range of seed speedups.

| Case in the kernel CSV | Input dimensions |
|---|---|
| `ctc-T` | Time × batch × classes × maximum target length. 32×4×64×16, 128×32×64×32, 512×128×128×64 and 1024×64×128×128. Only the last input is BF16, the others are FP32. |
| `fla-*` | Batch × time × features. `long` 4×9216×256 FP32, `tail` 2×513×65 FP32, `wide` 4×2048×2048 FP16, `odd` 2×500×1000 FP16 and `bf16` 2×1025×65 BF16. |
| `qr-B_M` | Batch B of M × (M/2) matrices, FP32. |
| `rnnt-T` | Batch × time × targets. 64×150×72, 2×65×129 and 2×130×64. |
| `whisper-M` | M × N. 123×1500, 234×189, 10×20 and 32×16. |

The next performance question is whether a low-cost selector can avoid the regressions while accounting for specialization, compilation and host overhead. Keep stock in the candidate set.
