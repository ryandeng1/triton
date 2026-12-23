"""Test descriptor-fed GEMMs and removal of the library's separate split-K reduction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.compiler import CompiledKernel
from triton.tools.tensor_descriptor import TensorDescriptor
from triton_kernels.matmul import matmul
from triton_kernels.matmul_details.opt_flags import scoped_opt_flags_constraints

import work_comparison as w


@triton.jit
def tiled(a, b, c, n, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # As in tutorial 09, with B stored in K x N order like the pointer baseline.
    pid = tl.program_id(0)
    nr, nc = tl.cdiv(n, BM), tl.cdiv(n, BN)
    first = pid // (8 * nc) * 8
    group = tl.minimum(nr - first, 8)
    row = (first + pid % group) * BM
    col = (pid % (8 * nc) // group) * BN
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(n, BK)):
        x = a.load([row, i * BK])
        y = b.load([i * BK, col])
        acc = tl.dot(x, y, acc)
    c.store([row, col], acc.to(tl.float16))


def descriptor(case, ctas, bn, stages):
    bm, bk, n = 128 * ctas, 64, case.n
    grid = (triton.cdiv(n, bm) * triton.cdiv(n, bn),)
    args = [TensorDescriptor.from_tensor(t, shape)
            for t, shape in zip(case.args[:3], ([bm, bk], [bk, bn], [bm, bn]), strict=True)]

    def run():
        return tiled[grid](*args, n, bm, bn, bk, num_ctas=ctas, num_stages=stages, num_warps=4)

    kernel = run()
    scope = f"tcgen05.mma.cta_group::{ctas}"
    if scope not in kernel.asm["ptx"]:
        raise ValueError(f"missing {scope}")
    return run, dict(grid=grid[0], bm=bm, bn=bn, bk=bk, ctas=ctas, stages=stages,
                     shared=kernel.metadata.shared, registers=kernel.n_regs, spills=kernel.n_spills,
                     scope=scope, cubin=sha256(kernel.asm["cubin"]).hexdigest())


def library(case, split):
    a, b, c = case.args[:3]
    constraints = {} if split else {"split_k": 1}

    def call():
        with scoped_opt_flags_constraints(constraints):
            return matmul(a, b, None, c=c)

    seen = []
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *args):
        seen.append(dict(name=kernel.name, grid=list(grid), cubin=sha256(kernel.asm["cubin"]).hexdigest()))
        return original(kernel, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        case.check(call)
    return call, seen


def choose(name):
    case = w.make_case(name, 1)
    graphs, metadata = {}, {}
    for ctas in (1, 2):
        for bn in (64, 128, 256):
            for stages in (2, 3):
                run, meta = descriptor(case, ctas, bn, stages)
                case.check(run)
                key = (ctas, bn, stages)
                metadata[key] = meta
                graphs[key] = w.graph(run)
    samples = w.time_graphs(graphs, 24, 0)
    winners = {f"cta{c}": min((k for k in graphs if k[0] == c), key=lambda k: median(samples[k])) for c in (1, 2)}
    return dict(winners=winners, candidates=[dict(**metadata[k], us=median(samples[k])) for k in graphs])


def compare(name, tuning, seed):
    ref = json.loads((w.DEFAULT / f"bench-{seed}.json").read_text())["results"][name]["triton"]
    case = w.make_case(name, seed)
    pointer, base = case.bind(ref["options"])
    if w.info(case, base) != ref:
        raise ValueError("pointer binary changed")
    runs = {"pointer": pointer, "torch": case.native}
    metadata = {}
    for label, config in tuning["winners"].items():
        runs[label], metadata[label] = descriptor(case, *config)
    for split, label in [(True, "library"), (False, "unsplit")]:
        runs[label], metadata[label] = library(case, split)
    graphs = {}
    for label, run in runs.items():
        if label != "torch":
            case.check(run)
        graphs[label] = w.graph(run)
    samples = w.time_graphs(graphs, 60, 0)
    for label, graph in graphs.items():
        if label != "torch":
            case.check(graph.replay)
    for output in case.expected:
        output.fill_(float("nan"))
    graphs["torch"].replay()
    torch.testing.assert_close(case.actual[0], case.expected[0], atol=0, rtol=0)
    print(name, seed, {k: round(median(s), 3) for k, s in samples.items()}, flush=True)
    return dict(case=name, seed=seed, metadata=metadata, samples_us=samples, exact=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    names = [c for c in w.CASES if c.startswith("mm")]
    with torch.cuda.stream(torch.cuda.Stream()):
        tuning = {name: choose(name) for name in names}
        rows = [compare(name, tuning[name], seed) for seed in w.SEEDS for name in names]
    with args.output.open("x") as f:
        json.dump(dict(tuning=tuning, records=rows, calls=w.CALLS, environment=w.environment()), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
