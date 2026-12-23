"""Check the static screen against live Triton specializations and a library GEMM."""
import argparse
from functools import cache
import json
from pathlib import Path
import tempfile
from types import FunctionType
from unittest.mock import patch

import torch
import triton
from triton.compiler import CompiledKernel
from triton_kernels.matmul import matmul

import work_comparison as w
from work_screen import measure


@cache
def fixed_kernel(fn, constants):
    # Recreate the JIT function with only scalar integers made constexpr.
    # Retain JIT modules across graph captures. Unloading a module in a
    # Python garbage collection cycle would invalidate an active capture.
    f = fn.fn
    g = FunctionType(f.__code__, f.__globals__, f.__name__, f.__defaults__, f.__closure__)
    g.__annotations__ = dict(f.__annotations__)
    for name in constants:
        g.__annotations__[name] = triton.language.constexpr
    return triton.jit(g)


def stats(case, kernel):
    meta = w.info(case, kernel)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernel.cubin"
        path.write_bytes(kernel.asm["cubin"])
        meta["stats"], meta["code"] = measure(path)
    return meta


def runs(name, seed, ref):
    case = w.make_case(name, seed)
    gemm = name.startswith("mm")
    base, ordinary = case.bind(ref["options"] if gemm else None)
    if w.info(case, ordinary) != ref:
        raise ValueError("baseline does not match the paired comparison")
    constants = tuple(k for k, v in zip(case.fn.arg_names, case.args) if type(v) is int)
    case.fn = fixed_kernel(case.fn, constants)
    fixed, alternate = case.bind()
    metadata = dict(base=stats(case, ordinary), fixed=stats(case, alternate))
    variants = dict(base=base, fixed=fixed, torch=case.native)
    case.check(base)
    case.check(fixed)
    if gemm:
        a, b, c = case.args[:3]

        def library():
            return matmul(a, b, None, c=c)

        captured = []
        original = CompiledKernel.launch_metadata

        def observe(kernel, grid, stream, *args):
            kernel._init_handles()
            captured.append(dict(name=kernel.name, grid=list(grid), registers=kernel.n_regs,
                                 shared=kernel.metadata.shared, warps=kernel.metadata.num_warps,
                                 cubin=w.hashlib.sha256(kernel.asm["cubin"]).hexdigest()))
            return original(kernel, grid, stream, *args)

        with patch.object(CompiledKernel, "launch_metadata", observe):
            case.check(library)
        metadata["library"] = captured
        variants["library"] = library
    return case, variants, metadata


def experiment(name, seed, ref, profile):
    case, variants, metadata = runs(name, seed, ref)
    if profile:
        for label, fn in variants.items():
            for _ in range(12):
                fn()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(f"work_{name}_{label}"):
                fn()
            torch.cuda.synchronize()
        return
    graphs = {k: w.graph(v) for k, v in variants.items()}
    native_out = list(case.expected)
    times = w.time_graphs(graphs, 60, 0)
    for k, graph in graphs.items():
        if k != "torch":
            case.check(graph.replay)
    for output in native_out:
        output.fill_(float("nan"))
    graphs["torch"].replay()
    for x, y in zip(case.actual, native_out, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    ratios = {k: w.spread([x / y for x, y in zip(times["base"], t, strict=True)]) for k, t in times.items()}
    print(name, seed, {k: round(w.median(v), 3) for k, v in times.items()}, flush=True)
    return dict(metadata=metadata, exact=True, samples_us=times, base_over=ratios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--cases", nargs="+", default=w.CASES)
    args = parser.parse_args()
    if not args.profile and args.output is None:
        parser.error("--output is required for timings")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        env = w.environment()
        records = []
        for i, seed in enumerate(w.SEEDS[:1] if args.profile else w.SEEDS):
            reference = json.loads((w.DEFAULT / f"bench-{seed}.json").read_text())["results"]
            for name in reversed(args.cases) if i % 2 else args.cases:
                result = experiment(name, seed, reference[name]["triton"], args.profile)
                if result:
                    records.append(dict(case=name, seed=seed, **result))
    if not args.profile:
        with args.output.open("x") as out:
            json.dump(dict(environment=env, calls_per_graph=w.CALLS, records=records), out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
