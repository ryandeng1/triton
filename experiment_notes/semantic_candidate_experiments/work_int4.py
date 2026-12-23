"""Compare packed one-row INT4 strategies on the same logical data."""
import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import triton
import triton.language as tl

from optimization_census import digest, save
import work_comparison as w
from work_broadcast import build, int4, KEY


@triton.jit
def packed_mv(a, b, c, HALF_K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    s = tl.zeros((BN, BK), tl.float32)
    for i in range(HALF_K // BK):
        idx = i * BK + tl.arange(0, BK)
        even = tl.load(a + 2 * idx).to(tl.float32)
        odd = tl.load(a + 2 * idx + 1).to(tl.float32)
        pair = tl.load(b + cols[:, None] * HALF_K + idx[None, :])
        lo = ((pair << 4) >> 4).to(tl.float32)
        hi = (pair >> 4).to(tl.float32)
        s += lo * even[None, :] + hi * odd[None, :]
    tl.store(c + cols, tl.sum(s, axis=1))


def native(a, b):
    # ATen packs even K high, using unsigned nibbles centered on 8.
    n, half_k = b.T.shape
    weights = torch.stack(((b << 4) >> 4, b >> 4), dim=1).reshape(2 * half_k, n).T.contiguous()
    u = (weights + 8).to(torch.uint8)
    packed = torch.ops.aten._convert_weight_to_int4pack((u[:, ::2] << 4) | u[:, 1::2], 8)
    scales = torch.zeros((2 * half_k // 32, n, 2), device=a.device, dtype=a.dtype)
    scales[:, :, 0] = 1

    def run():
        return torch.ops.aten._weight_int4pack_mm(a, packed, 32, scales)

    return run


def bind(args, bn, bk):
    a, b, c = args[:3]
    assert c.numel() % bn == 0 and b.shape[0] % bk == 0
    return lambda: packed_mv[(c.numel() // bn,)](a, b, c, b.shape[0], bn, bk, num_warps=4)


def checked_graph(run, out, ref):
    out.fill_(float("nan"))
    kernel = run()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    return w.graph(run), kernel


def tune():
    args, [out], [ref] = int4(1)
    graphs, blobs = {}, {}
    for bn in (1, 4, 8, 16):
        for bk in (128, 512, 1024):
            graph, kernel = checked_graph(bind(args, bn, bk), out, ref)
            graphs[bn, bk] = graph
            blobs[bn, bk] = digest(kernel.asm["cubin"])
    times = w.time_graphs(graphs, 24, 0)
    winner = min(times, key=lambda k: median(times[k]))
    return dict(winner=winner, cubin=blobs[winner], candidates=[
        dict(bn=bn, bk=bk, us=median(v), cubin=blobs[bn, bk]) for (bn, bk), v in times.items()])


def compare(kernels, other, tuning, seed, k, n):
    args, [out], [ref] = int4(seed, k, n)
    runs = {name: (lambda fn=fn: fn(*args)) for name, fn in kernels.items()}
    if not kernels:
        runs["base"] = lambda: other[(n // 128,)](*args, num_warps=4, num_stages=4)
    runs["second_config"] = lambda: other[(n // 256,)](*args[:12], 128, 256, 128, 32, num_warps=8, num_stages=4)
    runs["vector"] = bind(args, *tuning["winner"])
    graphs, blobs = {}, {}
    for label, run in runs.items():
        graphs[label], kernel = checked_graph(run, out, ref)
        if kernel is not None:
            blobs[label] = digest(kernel.asm["cubin"])
    if kernels:
        assert blobs["vector"] == tuning["cubin"]
    call = native(*args[:2])
    torch.testing.assert_close(call(), ref, atol=0, rtol=0)
    # Retain the final captured tensor for the native functional API.
    holder = []

    def run_native():
        holder[:] = [call()]

    graphs["aten"] = w.graph(run_native)
    samples = w.time_graphs(graphs, 60, 0)
    for name, graph in graphs.items():
        output = holder[0] if name == "aten" else out
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, ref, atol=0, rtol=0)
    print(k, n, seed, {k: median(v) for k, v in samples.items()}, flush=True)
    return dict(seed=seed, k=k, n=n, cubins=blobs, samples_us=samples, exact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    args = p.parse_args()
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        kernels, metadata = build(args.cache, Path(tmp), KEY, None)
        other = w.definitions(w.OPS / "int4_gemm/kernel.py", ["matmul_kernel"])["matmul_kernel"]
        tuning = tune()
        # Freeze the one-row configuration on the other three shapes in
        # TritonBench. The PTX intervention only targets the original shape.
        shapes = [(8192, 1280), (1024, 8192), (8192, 7168), (3584, 8192)]
        rows = [compare(kernels if (k, n) == shapes[0] else {}, other, tuning, seed, k, n)
                for k, n in shapes for seed in w.SEEDS]
        save(args.output, dict(key=KEY, metadata=metadata, tuning=tuning, records=rows,
                               environment=w.environment(), calls=w.CALLS))


if __name__ == "__main__":
    main()
