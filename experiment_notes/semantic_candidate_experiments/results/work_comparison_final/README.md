# Paired CUDA graph timings on NVIDIA B200

The strongest alternative here is native PyTorch matrix multiplication. Across three seeds it ran 1.42–2.07× faster than the tuned Triton tutorial on these square FP16 matrices. TritonBench softmax and LayerNorm were faster than the corresponding native PyTorch calls. These timings compare implementations. A latency difference alone cannot identify an instruction or compiler pass responsible for it.

## Measurements

Each latency is the median of the three per-seed medians in microseconds per call. The ratio column gives the range of the three median paired ratios. Values over one favor PyTorch. Softmax and LayerNorm shapes give rows × columns. For matrix multiplication the listed size equals M, N and K.

| Case | Triton µs | PyTorch µs | Triton time / PyTorch time |
|---|---:|---:|---:|
| softmax_4096x1024 | 3.651 | 7.959 | 0.459–0.460 |
| softmax_4096x2048 | 6.228 | 25.112 | 0.248–0.248 |
| softmax_4096x4096 | 12.261 | 48.136 | 0.254–0.256 |
| layer_4096x1024 | 4.489 | 11.798 | 0.379–0.380 |
| layer_4096x2048 | 7.699 | 15.804 | 0.487–0.487 |
| layer_4096x4096 | 10.432 | 25.481 | 0.409–0.411 |
| mm_512 | 3.833 | 2.207 | 1.710–1.752 |
| mm_1024 | 7.630 | 3.712 | 2.044–2.065 |
| mm_2048 | 16.940 | 11.936 | 1.421–1.422 |

The three `bench-*.json` files contain the per-call times from 40 paired rounds for each case and seed. Each observation divides CUDA event time by 32 calls in a captured graph. Each implementation gets 10 warmup calls and four graph replays before timing. Each pair alternates which implementation runs first. Seed 22 also reverses the case order and starts with PyTorch. Seeds 11, 22 and 33 use new inputs, graph captures and warmups within one process. The tests reuse inputs with warm caches and exclude host dispatch, allocation setup and compilation.

## What the comparisons cover

- Softmax runs TritonBench's one-program-per-row `softmax_kernel` and its NVIDIA heuristic against `torch.softmax(..., dim=-1, out=...)`.
- LayerNorm runs TritonBench's `_layer_norm_fwd_row` using the wrapper's warp count against `torch.native_layer_norm`. Both write FP16 affine output and FP32 per-row mean and reciprocal standard deviation with epsilon 1e-5. The functional native API avoids the extra copies possible with the out overload. CUDA graph capture reserves the native result buffers.
- Matrix multiplication uses the unmodified body of `python/tutorials/03-matrix-multiplication.py` with contiguous row-major FP16 inputs and output, no activation and no bias. The native call is `torch.mm(..., out=...)` with default library dispatch. Triton accumulates in FP32. PyTorch's default allows reduced precision in intermediate FP16 reductions. The exact-value test uses independent random entries from {-1, 0, 1}, with K ≤ 2048, so every partial integer sum is exactly representable in FP16. See [tuning.json](tuning.json) for the eight CUDA configurations before the tutorial's FP8 section. A separate seed-1 run measured all eight per shape in 16 rotating rounds, with correctness checks. The lowest median won and its launch configuration was frozen across the three timing runs. This finite search cannot establish the best possible Triton latency.

Both sides use the same device input tensors. Softmax and LayerNorm use adjacent random ±1 pairs with opposite signs, shifted by per-row random integers in [16, 31]. LayerNorm scale and bias are random multiples of 1/8 in [-2, 2]. This constrains reduction-order differences. An earlier pilot with smaller shifts found tiny floating-point differences. All final paired comparisons passed zero relative and absolute tolerance, including all saved statistics and replayed outputs. This establishes agreement on these structured inputs. General floating-point inputs can round differently.

## Reproduction

Use the local Triton build and sibling TritonBench checkout at `1456ea53ae184e6d7fc6f1eeafbf8a9e43efead6`. The script extracts JIT definitions from the source files to skip top-level example launches and autotuning. Run from `experiment_notes/semantic_candidate_experiments` with a fresh output directory.

```sh
../../../.venv-semantic/bin/python -B work_comparison.py --output /tmp/work-comparison-rerun
../../../.venv-semantic/bin/python -B work_comparison.py --profile --pairs 3
```

The second command uses the checked-in seed-11 timing file by default. It verifies configuration, TTIR and cubin hashes, runtime versions and SHA-256 hashes of the loaded PyTorch CUDA, cuBLAS and cuBLASLt libraries. Those library hashes do not establish which internal native kernel was selected. Each NVTX range named `work_{case}_{pair}_{triton|torch}` contains one invocation after 15 warmup calls. A native invocation may involve multiple GPU launches. Include every launch in the range when counting work.
