"""Compare scratch allocation on real triton_kernels and TritonBench kernels.

Run from the Triton checkout with PYTHONPATH=python/triton_kernels, a CUDA
build of Triton, PyTorch, nvdisasm and a sibling tritonbench checkout.
Pass --output with a new JSON path.
Times are per kernel in a CUDA graph, excluding input restoration.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
from triton.experimental.semantic_contracts.native import _cuda_kernel_residency
from triton_kernels.reduce import _create_row_idxs
from triton_kernels.tensor_details.bitmatrix import _bitmatrix_metadata_compute_stage1

ENV = "TRITON_RENAME_SCRATCH"


def row_indices():
    # tests/test_reduce.py::test_op[0-broadcast_n-float32-5-9999-2345-None]
    k, rows, block, group = 5, 9999, 512, 32
    grid = triton.cdiv(rows, block)
    mask = (torch.rand(k, rows, device="cuda") > 0.3).to(torch.int8)
    counts = torch.empty(rows, dtype=torch.int16, device="cuda")
    indices = torch.empty(rows, dtype=torch.int32, device="cuda")
    expected = mask.sum(0, dtype=torch.int16)
    order = torch.empty_like(indices)
    # Each CTA visits interleaved groups, then stably partitions its own
    # rows into buckets with >=4, 3, 2 and <=1 active inputs.
    groups = torch.arange(grid * block, device="cuda").view(-1, grid, group)
    for idx in groups.transpose(0, 1).flatten(1):
        idx = idx[idx < rows]
        keys = expected[idx].clamp(1, 4)
        order[idx] = idx[torch.argsort(keys, descending=True, stable=True)].int()

    def reset():
        counts.fill_(-1)
        indices.fill_(-1)

    def check():
        torch.testing.assert_close(counts, expected, rtol=0, atol=0)
        torch.testing.assert_close(indices, order, rtol=0, atol=0)

    args = (mask, rows, 1, counts, indices, rows, None, k, block, 8, group)
    return _create_row_idxs, grid, 8, [args] * 64, reset, check


def bitmatrix(copies=16):
    # tests/test_tensor.py::test_make_bitmatrix_metadata[63-811-17111]
    rows, cols, k = 17111, 811, 63
    combined = torch.empty(2 * rows * k, dtype=torch.int32, device="cuda")
    n = triton.cdiv(rows, 32)
    # Make valid per-column counts for each 32-row group. Match the padded,
    # column-major storage produced by sum_bitmatrix_rows.
    chosen = torch.rand(rows, cols, device="cuda").topk(k).indices
    group = torch.arange(rows, device="cuda")[:, None] // 32
    counts = torch.bincount((chosen + group * cols).flatten(), minlength=n * cols).view(n, cols).int()
    sums = counts.sum(0, dtype=torch.int32)
    offsets = torch.empty_like(sums)
    prefix = counts.cumsum(0, dtype=torch.int32) - counts
    col_prefix = sums.cumsum(0, dtype=torch.int32) - sums
    # The kernel updates partial counts in place. Each graph node gets
    # independent inputs so every invocation starts from the same values.
    bank = torch.empty((copies, 832, 536), dtype=torch.int32, device="cuda").transpose(1, 2)[:, :n, :cols]

    def reset():
        bank.copy_(counts)
        combined.zero_()
        offsets.fill_(-1)

    def check():
        torch.testing.assert_close(bank, prefix.expand_as(bank), rtol=0, atol=0)
        torch.testing.assert_close(offsets, col_prefix, rtol=0, atol=0)
        torch.testing.assert_close(combined, torch.full_like(combined, -1), rtol=0, atol=0)

    grid = triton.cdiv(combined.numel(), 1024) + cols + 1
    args = [(combined, combined.numel(), -1, 1024, sums, offsets, cols, part, n, *part.stride(), 512, 512)
            for part in bank]
    return _bitmatrix_metadata_compute_stage1, grid, 4, args, reset, check


def layer_norm():
    # TritonBench LayerNorm backward, final reduction of partial gradients.
    path = Path(__file__).resolve().parents[3] / "tritonbench/tritonbench/operators/layer_norm/tutorial.py"
    spec = importlib.util.spec_from_file_location("layer_norm_tutorial", path)
    tutorial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tutorial)
    m, n = 256, 1024
    # Keep every possible partial sum exactly representable in FP32.
    inputs = [torch.randint(-32, 33, (m, n), device="cuda").float() for _ in range(2)]
    expected = [x.sum(0) for x in inputs]
    outputs = [torch.empty_like(x) for x in expected]

    def reset():
        for y in outputs:
            y.fill_(float("nan"))

    def check():
        for y, ref in zip(outputs, expected):
            torch.testing.assert_close(y, ref, rtol=0, atol=0)

    args = (*inputs, *outputs, m, n)
    return tutorial._layer_norm_bwd_dwdb, n // 32, 4, [args] * 64, reset, check


def batched_matmul():
    # Use the library launcher to bind the full generated kernel signature.
    # No split-K, output accumulation or other mutable launch state.
    from triton.compiler import CompiledKernel
    from triton_kernels.matmul import matmul
    from triton_kernels.matmul_details.opt_flags import scoped_opt_flags_constraints

    batch, m, n, k = 10, 400, 400, 320
    a = torch.randint(-1, 2, (batch, m, k), device="cuda").half()
    b = torch.randint(-1, 2, (batch, k, n), device="cuda").half()
    bias = torch.randint(-2, 3, (batch, n), device="cuda").float()
    out = torch.empty((batch, m, n), device="cuda", dtype=torch.float16)
    expected = (torch.bmm(a.float(), b.float()) + bias[:, None, :]).half()
    launches = []
    original = CompiledKernel.launch_metadata

    def capture(kernel, grid, stream, *args):
        launches.append((kernel, grid, args))
        return original(kernel, grid, stream, *args)

    with scoped_opt_flags_constraints(dict(block_m=16, split_k=1, is_persistent=False)), \
            patch.object(CompiledKernel, "launch_metadata", capture):
        matmul(a, b, bias, c=out)
    (kernel, grid, args), = launches
    if not kernel.name.startswith("_matmul_") or len(grid) != 1:
        raise RuntimeError(f"unexpected matmul launch {kernel.name} {grid}")

    def reset():
        out.fill_(float("nan"))

    def check():
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    check()
    return kernel.src.fn, grid[0], kernel.metadata.num_warps, [args] * 16, reset, check, kernel.metadata.num_stages


def compile_variant(fn, grid, warps, args, mode, stages=None):
    fn.device_caches.clear()
    with TemporaryDirectory() as cache, patch.dict(os.environ, {ENV: str(mode), "TRITON_CACHE_DIR": cache}):
        opts = {} if stages is None else {"num_stages": stages}
        kernel = fn.warmup(*args, grid=(grid,), num_warps=warps, **opts)
        flag = getattr(kernel.metadata, ENV, None)
        if flag != str(bool(mode)).lower():
            raise RuntimeError(f"{ENV}={mode} missing or incorrect in compiler metadata ({flag!r})")
        kernel._init_handles()
        cubin = kernel.asm["cubin"]
        path = next(Path(p) for p in kernel.metadata_group.values() if p.endswith(".cubin"))
        if path.read_bytes() != cubin:
            raise RuntimeError("Disassembly input differs from the loaded cubin")
        sass = subprocess.check_output(["nvdisasm", "-g", str(path)], text=True)
        info = dict(flag=flag, key=kernel.hash, ttir=sha256(kernel.asm["ttir"].encode()).hexdigest(),
                    cubin=sha256(cubin).hexdigest(), cubin_bytes=len(cubin), bar_sync=sass.count("BAR.SYNC"),
                    **_cuda_kernel_residency(kernel, torch.cuda.current_device()))
        if info["shared_bytes"] != kernel.metadata.shared:
            raise RuntimeError("Unexpected additional shared memory reserved by the launcher")
    return kernel, info


def spread(samples):
    qs = quantiles(samples, n=10, method="inclusive")
    return dict(p10=qs[0], median=median(samples), p90=qs[-1])


def measure(case, rounds):
    fn, grid, warps, calls, reset, check, *stages = case()
    graphs, variants, kernels = {}, {}, {}
    for mode, name in enumerate(("off", "on")):
        kernels[name], variants[name] = compile_variant(fn, grid, warps, calls[0], mode, *stages)
        # Keep both modules alive while replaying captured launches.
        launch = kernels[name][grid, 1, 1]
        reset()
        for args in (calls if rounds else calls[:1]):
            launch(*args)
        check()
        if not rounds:
            continue
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            for args in calls:
                launch(*args)
        for _ in range(5):
            reset()
            graphs[name].replay()
        check()
    off, on = variants["off"], variants["on"]
    if off["ttir"] != on["ttir"] or off["key"] == on["key"]:
        raise RuntimeError("Expected identical TTIR and distinct compiler cache keys")
    if off["shared_bytes"] != on["shared_bytes"]:
        raise RuntimeError("Shared memory usage changed")
    record = dict(kernel=fn.__name__, grid=grid, warps=warps, variants=variants,
                  exact_checks_passed=True, cubin_changed=off["cubin"] != on["cubin"])
    if not rounds:
        return record

    samples = {"off": [], "on": []}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(rounds):
        for name in (("off", "on") if i % 2 == 0 else ("on", "off")):
            reset()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / len(calls))
            if i == rounds - 1:
                check()
    ratios = [a / b for a, b in zip(samples["off"], samples["on"])]
    return dict(**record, calls_per_graph=len(calls), samples_us=samples,
                timing_us={name: spread(values) for name, values in samples.items()}, paired_off_over_on=spread(ratios))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--check-only", action="store_true", help="one launch per variant, with no graph timing")
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("--rounds must be at least 2")
    if args.check_only:
        args.rounds = 0
    torch.manual_seed(args.seed)
    cases = (row_indices, (lambda: bitmatrix(1)) if args.check_only else bitmatrix, layer_norm, batched_matmul)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [measure(case, args.rounds) for case in cases]
    with args.output.open("x") as out:
        json.dump(dict(seed=args.seed, rounds=args.rounds, order="alternating off first in even rounds (zero-based)"
                       if args.rounds else "check off then on",
                       device=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                       results=results), out, indent=2)
        out.write("\n")
    for row in results:
        print(row["kernel"], row.get("timing_us"), "paired off/on", row.get("paired_off_over_on"))


if __name__ == "__main__":
    main()
