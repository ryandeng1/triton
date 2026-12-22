#!/usr/bin/env python3
"""Compare the TE row-map sort with reverse compaction on a CUDA device.

    python te_compaction_experiment.py --output /tmp/te-compaction

For a binary routing matrix, pass 1 numbers selected tokens within a block
and pass 2 prefixes those ranks in expert-major order. For a fixed token,
nonnegative destinations therefore strictly increase with expert ID, even
after capacity drops. Descending sort of the valid entries is just reverse
compaction. This assumes representable int32 offsets, ranks and counts,
disjoint buffers, and unchanged pass-2 results. It does not apply to arbitrary
row maps. This is a source experiment, without automatic proof discovery.

All three variants use TE's fixed 1024-token first two passes, making masked-out
workspace contributions explicitly zero in pass 2. Times cover GPU work for
pass 3 alone and all three passes. Allocation, graph capture, input restoration,
host dispatch and use of the finished map are excluded.
"""
import argparse
import ast
from pathlib import Path
import random
from statistics import median

import torch
import triton
import triton.language as tl
import triton._C.libtriton as native

import cross_kernel_pipeline_experiment as common
import te_kernels as te

WARPS = (1, 2, 4, 8)
MODES = ("sort", "packed", "compact")
REPLAYS = 16
SEEDS = (307, 401, 503)
CASES = ((1024, 16, 2), (512, 16, 4), (256, 16, 8), (4096, 64, 4), (4096, 128, 8))
BLOCK = 1024
POISON = -987654


# Adapted from vendor/transformer_engine_permutation.py, NVIDIA, Apache-2.0.
@triton.jit
def _prefix(row_map, counts, tokens, capacity, stride, WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    expert, block = tl.program_id(0), tl.program_id(1)
    chunk = expert * tl.cdiv(tokens, BLOCK_SIZE) + block
    token = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    addr = row_map + token * stride + expert
    local = tl.load(addr, token < tokens, other=0)
    offs = tl.arange(0, WIDTH)
    before = tl.load(counts + offs, offs < chunk, other=0)
    dest = tl.where(local == 0, -1, local + tl.sum(before) - 1)
    tl.store(addr, tl.where(dest >= capacity, -1, dest), token < tokens)


@triton.jit
def _packed(row_map, stride, EXPERTS: tl.constexpr, WIDTH: tl.constexpr):
    # Valid even for unordered destination IDs. Requires dest*WIDTH + expert
    # to fit int32 and nonnegative destinations to be distinct per row.
    row = row_map + tl.program_id(0) * stride
    expert = tl.arange(0, WIDTH)
    dest = tl.load(row + expert, expert < EXPERTS, other=-1)
    count = tl.sum((dest != -1).to(tl.int32), 0)
    key = tl.sort(dest * WIDTH + expert, descending=True).to(tl.uint32)
    tl.store(row + expert, key // WIDTH, expert < count)
    tl.store(row + EXPERTS + expert, key & (WIDTH - 1), expert < count)
    tl.store(row + 2 * EXPERTS, count)


@triton.jit
def _compact(row_map, stride, EXPERTS: tl.constexpr, WIDTH: tl.constexpr, MULTIWARP: tl.constexpr):
    row = row_map + tl.program_id(0) * stride
    expert = tl.arange(0, WIDTH)
    dest = tl.load(row + expert, expert < EXPERTS, other=-1)
    valid = dest != -1
    flags = valid.to(tl.int32)
    count = tl.sum(flags, 0)
    rank = count - tl.cumsum(flags, 0)
    if MULTIWARP:
        # All original destinations must be read before any in-place write.
        tl.debug_barrier()
    tl.store(row + rank, dest, valid)
    tl.store(row + EXPERTS + rank, expert, valid)
    tl.store(row + 2 * EXPERTS, count)


def prepare(shape, seed, boundary=False):
    m, e, k = shape
    assert 0 <= k <= e and m * (2 * e + 1) < 2**31
    rng = torch.Generator().manual_seed(seed)
    selected = torch.rand((m, e), generator=rng).argsort(1)[:, :k]
    routing = torch.zeros((m, e), dtype=torch.int32).scatter_(1, selected, 1)
    if boundary:
        routing[::7] = 0
        routing[1::11, ::2] = 0
    total = int(routing.sum())
    cap = max(total - 3, 0) if boundary else total
    # Independent integer oracle in expert-major order. Verify even the unused
    # slots, which must retain their original pass-2 or poison values.
    ids = routing.T.contiguous().flatten().cumsum(0).reshape(e, m).T - 1
    valid = (routing != 0) & (ids < cap)
    before = torch.full((m, 2 * e + 1), POISON, dtype=torch.int32)
    before[:, :e] = torch.where(valid, ids, -1)
    dest, experts = before[:, :e].sort(dim=1, descending=True)
    expected = before.clone()
    expected[:, :e] = torch.where(dest >= 0, dest, before[:, :e])
    expected[:, e:2 * e] = torch.where(dest >= 0, experts, POISON)
    expected[:, -1] = valid.sum(1)
    return routing, cap, before.cuda(), expected.cuda()


def study(shape, seed, choices=None, boundary=False):
    m, e, k = shape
    original, cap, before, expected = prepare(shape, seed, boundary)
    routing = original.cuda()
    grid = (e, triton.cdiv(m, BLOCK))
    workspace = torch.empty(grid, device="cuda", dtype=torch.int32)
    size = REPLAYS * m * (2 * e + 1)
    storage = torch.full((size + 256,), POISON, device="cuda", dtype=torch.int32)
    rows = storage[128:-128].view(REPLAYS, m, 2 * e + 1)
    maps = rows.unbind()
    width = triton.next_power_of_2(e)
    assert cap * width <= 2**31, "packed control could overflow"

    def first_two(out):
        te._row_id_map_pass_1_kernel[grid](routing, m, *routing.stride(), *out.stride(), out, workspace, BLOCK)
        _prefix[grid](out, workspace, m, cap, out.stride(0), triton.next_power_of_2(workspace.numel()), BLOCK)

    def launch(out, mode, warps, all_passes):
        if all_passes:
            first_two(out)
        if mode == "sort":
            return te._row_id_map_pass_3_kernel[(m,)](out, *out.stride(), e, width, num_warps=warps)
        if mode == "packed":
            return _packed[(m,)](out, out.stride(0), e, width, num_warps=warps)
        assert mode == "compact"
        return _compact[(m,)](out, out.stride(0), e, width, warps > 1, num_warps=warps)

    maps[0].fill_(POISON)
    first_two(maps[0])
    assert torch.equal(maps[0], before), (shape, "prefix")
    result = dict(shape=shape, seed=seed, capacity=cap, empty_tokens=int((expected[:, -1] == 0).sum()),
                  drops=int(routing.sum()) - cap, resources={}, timing={})
    for label in ("pass3", "three_passes"):
        configs = choices[label] if choices else {f"{mode}.{w}": w for mode in MODES for w in WARPS}
        graphs = {}

        def reset():
            if label == "pass3":
                rows.copy_(before)
            else:
                rows.fill_(POISON)

        for name, warps in configs.items():
            mode = name.split(".")[0]
            reset()
            kernel = launch(maps[0], mode, warps, label == "three_passes")
            assert torch.equal(maps[0], expected), (shape, label, name)
            result["resources"][name] = dict(registers=kernel.n_regs, spills=kernel.n_spills,
                                             shared=kernel.metadata.shared)
            if boundary:
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for out in maps:
                    launch(out, mode, warps, label == "three_passes")
            graphs[name] = graph
            for _ in range(3):
                reset()
                graph.replay()
            assert torch.equal(rows, expected.expand_as(rows)), (shape, label, name, "replay")
        if boundary:
            continue
        samples, orders = {name: [] for name in graphs}, []
        rng = random.Random(seed)
        for _ in range(15 if choices else 9):
            order = list(graphs)
            rng.shuffle(order)
            orders.append(order)
            for name in order:
                # Each graph node consumes its own original map exactly once.
                reset()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[name].replay()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) * 1000 / REPLAYS)
        assert torch.equal(rows, expected.expand_as(rows))
        med = {n: median(s) for n, s in samples.items()}
        best = {mode: min((n for n in med if n.startswith(mode)), key=med.get) for mode in MODES}
        ratios = {ref: median(a / b for a, b in zip(samples[best[ref]], samples[best["compact"]]))
                  for ref in ("sort", "packed")}
        result["timing"][label] = dict(samples_us=samples, orders=orders, median_us=med, best=best, ratios=ratios)
    assert torch.equal(routing.cpu(), original)
    assert bool((storage[:128] == POISON).all()) and bool((storage[-128:] == POISON).all())
    result["exact"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    vendor = Path(te.__file__).parent / "vendor/transformer_engine_permutation.py"
    def bodies(path):
        return {f.name: ast.dump(ast.Module(body=f.body, type_ignores=[]))
                for f in ast.parse(Path(path).read_text()).body if isinstance(f, ast.FunctionDef)}
    pinned, local = bodies(vendor), bodies(te.__file__)
    for name in ("_compare_and_swap", "_bitonic_merge", "_argsort", "_row_id_map_pass_1_kernel",
                 "_row_id_map_pass_3_kernel"):
        assert pinned[name] == local[name]
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  driver_sha256=common.sha(__file__), kernels_sha256=common.sha(te.__file__),
                  vendor_sha256=common.sha(vendor), cuda=torch.version.cuda, screen_rounds=9, confirmation_rounds=15,
                  native_sha256=common.sha(native.__file__), replays=REPLAYS, warps=WARPS, cases=[], boundaries=[])
    for shape in CASES:
        screen = study(shape, 211)
        choices = {label: {n: int(n.split(".")[1]) for n in r["best"].values()}
                   for label, r in screen["timing"].items()}
        checks = [study(shape, seed, choices) for seed in SEEDS]
        summary = {}
        for label, config in choices.items():
            timings = [c["timing"][label] for c in checks]
            ratios = {ref: [t["ratios"][ref] for t in timings] for ref in ("sort", "packed")}
            summary[label] = dict(median_us={n: median(t["median_us"][n] for t in timings) for n in config},
                                  ratios=ratios, median_speedup={ref: median(rs) for ref, rs in ratios.items()})
        print(shape, summary, flush=True)
        report["cases"].append(dict(screen=screen, choices=choices, checks=checks, summary=summary))
        common.write(output / "results.json", report)
    for shape in ((17, 5, 0), (37, 7, 7), (1025, 17, 5), (2051, 65, 4), (63, 128, 8)):
        report["boundaries"].append(study(shape, 719, boundary=True))
    assert common.sha(native.__file__) == report["native_sha256"], "Compiler changed during experiment"
    common.write(output / "results.json", report)
    print("All tests passed", flush=True)


if __name__ == "__main__":
    main()
