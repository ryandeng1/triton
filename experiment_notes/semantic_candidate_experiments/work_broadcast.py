"""Test register reuse in archived INT4 GEMM and GroupNorm kernels, without changing the compiler."""
import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend, CUDAOptions
from triton.compiler import CompiledKernel

from optimization_census import ARCHIVE, HERE, digest, locate, read, save
import work_comparison as w
from work_screen import measure

KEY = "67a4ce7c5cc327f0c55bafa36f1af5ea33fc4cdde20eb9b45c8f50f1a950a9bc"


def replace_group(ptx, loads, moves):
    start = ptx.index(loads[0])
    end = ptx.index(loads[-1]) + len(loads[-1])
    region = ptx[start:end]
    instructions = [s.strip() for s in region.splitlines() if s.strip() and not s.strip().startswith(("//", ".loc"))]
    if instructions != [s.strip() for block in loads for s in block.splitlines()]:
        raise ValueError("unexpected PTX between loads")
    for old, new in zip(loads[1:], moves, strict=True):
        region = region.replace(old, new)
    return ptx[:start] + region + ptx[end:]


def reuse_int4(ptx):
    # Only accept these two straight-line sequences of 16 equal,
    # zero-padded loads. Reject any intervening instructions or labels.
    for first, pred, ptr in ((1, 4, 314), (18, 5, 43)):
        regs = [i for i in range(first, first + 16 + (first == 1)) if i != 2]
        loads = [f"mov.u16 %rs{i}, %rs2;\n\t@%p{pred} ld.global.b16 {{ %rs{i} }}, [ %rd{ptr} + 0 ];" for i in regs]
        ptx = replace_group(ptx, loads, [f"mov.b16 %rs{i}, %rs{first};" for i in regs[1:]])
    return ptx


def reuse_group(ptx, block):
    # GroupNorm uses four copies of each FP32 scale and bias address.
    start, count, pad, pred, ptr, hint = ((36, 8, 5, 1, 9, 2) if block == 8192 else (217, 2, 216, 26, 28, 1))
    for i in range(count):
        regs = range(start + i * 4, start + i * 4 + 4)
        loads = [f"mov.u32 %r{r}, %r{pad};\n\t@%p{pred} ld.global.L1::evict_last.L2::cache_hint.b32 "
                 f"{{ %r{r} }}, [ %rd{ptr + i} + 0 ], %rd{hint};" for r in regs]
        ptx = replace_group(ptx, loads, [f"mov.b32 %r{r}, %r{regs[0]};" for r in regs[1:]])
    return ptx


def build(cache, directory, key, block):
    path, meta = locate([cache], key)
    group = "inductor" if block else "original"
    archived = next(r for r in read(HERE / f"results/work_screen_final/{group}.json.gz") if r["key"] == key)
    if digest(path.with_suffix(".cubin").read_bytes()) != archived["cubin"]:
        raise ValueError("unexpected baseline")
    if block:
        signature = ["*fp32"] * 6 + ["i32", "i32"]
        options = {k: v for k, v in meta.items() if k in CUDAOptions.__dataclass_fields__ and k != "extern_libs"}
        grid = 64
    else:
        row = read(ARCHIVE / "operators/capture.json.gz")["binaries"][key]
        signature, options, grid = row["signature"], row["options"], 10
    src = SimpleNamespace(signature=dict(enumerate(signature)))
    target = GPUTarget(**meta["target"])
    backend = CUDABackend(target)
    opts = backend.parse_options({k: tuple(v) if isinstance(v, list) else v for k, v in options.items()})
    original = path.with_suffix(".ptx").read_text()
    edited = reuse_group(original, block) if block else reuse_int4(original)
    kernels, metadata = {}, {}
    for name, ptx in (("base", original), ("reuse", edited)):
        blob = backend.make_cubin(ptx, {}, opts, target.arch)
        cubin = directory / (name + ".cubin")
        cubin.write_bytes(blob)
        stats, code = measure(cubin)
        if name == "base" and code != archived["code"]:
            raise ValueError("reassembled control changed instructions")
        kernel = CompiledKernel(src, {cubin.name: cubin, "meta.json": path.with_suffix(".json")}, digest(blob))
        kernels[name] = kernel[grid, 1, 1]
        metadata[name] = dict(stats=stats, code=code, cubin=digest(blob), ptx=digest(ptx.encode()),
                              registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared)
    return kernels, metadata


def int4(seed, k=8192, n=1280):
    torch.manual_seed(seed)
    a = torch.randint(-3, 4, (1, k), device="cuda").bfloat16()
    b = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, device="cuda").T
    unpacked = torch.stack(((b << 4) >> 4, b >> 4), dim=1).reshape(k, n)
    reference = (a.float() @ unpacked.float()).bfloat16()
    out = torch.empty_like(reference)
    args = (a, b, out, 1, n, k, k, 1, 1, k // 2, n, 1, 16, 128, 256, 32)
    return args, [out], [reference]


def group_norm(seed):
    torch.manual_seed(seed)
    x = torch.randn((8, 64, 32, 32), device="cuda")
    w, b = torch.randn((2, 64), device="cuda")
    y, mean, rstd = torch.native_group_norm(x, w, b, 8, 64, 1024, 8, 1e-5)
    reference = [torch.nn.functional.silu(y), mean, rstd]
    out, mu, inv = [torch.empty_like(t) for t in reference]
    return (inv, out, x, w, b, mu, 64, 8192), [out, mu, inv], reference


def test(kernels, seed, phase, block):
    args, outputs, reference = (group_norm if block else int4)(seed)
    baseline = []

    def compare(fn):
        for out in outputs:
            out.fill_(float("nan"))
        fn()
        for out, ref in zip(outputs, reference, strict=True):
            tol = 1e-5 if block else 0
            torch.testing.assert_close(out, ref, rtol=tol, atol=tol)
        if not baseline:
            baseline.extend(out.clone() for out in outputs)
        for out, ref in zip(outputs, baseline, strict=True):
            torch.testing.assert_close(out, ref, rtol=0, atol=0)

    graphs = {}
    for name, kernel in kernels.items():
        def run(fn=kernel):
            fn(*args)

        compare(run)
        graphs[name] = w.graph(run)
    samples = w.time_graphs(graphs, 100, phase)
    for graph in graphs.values():
        compare(graph.replay)
    ratios = [b / r for b, r in zip(samples["base"], samples["reuse"], strict=True)]
    print(seed, {k: median(s) for k, s in samples.items()}, w.spread(ratios))
    return dict(seed=seed, samples_us=samples, base_over_reuse=w.spread(ratios), exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inductor-cache", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        index = json.loads((HERE / "results/work_inductor_final/index.json").read_text())
        cases = {"int4": (KEY, None)}
        for prefix, block in (("3bba5d8043", 8192), ("cb7ef6022c", 1024)):
            key, = [k for k in index if k.startswith(prefix)]
            cases[f"group_{block}"] = key, block
        results = {}
        for name, (key, block) in cases.items():
            kernels, metadata = build(args.inductor_cache if block else args.cache, Path(tmp), key, block)
            rows = [test(kernels, seed, i, block) for i, seed in enumerate(w.SEEDS)]
            results[name] = dict(key=key, metadata=metadata, records=rows)
        save(args.output, dict(cases=results, environment=w.environment(), calls=w.CALLS))


if __name__ == "__main__":
    main()
