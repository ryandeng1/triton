#!/usr/bin/env python3
"""Synthetic sparse lookup-table broadcast into a shared FP32 state array.

Run with a local Triton CUDA build and an unused output directory::

    python experiment_notes/semantic_candidate_experiments/indirect_drf_experiment.py --output /tmp/drf-indirect

Every group broadcasts one gathered feature vector to scattered rows, adding
the row number. Only the reference implementation manually caches the vector.
"""

import argparse
from pathlib import Path
import statistics

import torch
import triton
import triton._C.libtriton as native
import triton.language as tl

import cross_kernel_pipeline_experiment as common


GROUPS, ROWS, WIDTH = 32, 512, 128
GRIDS, WARPS = (8, 16, 32, 64, 128, 256, ROWS), (1, 2, 4)
MODES = ("base", "drf", "manual", "flat")
SCREEN_SEED, TEST_SEEDS = 41337, (51217, 61231, 71233)
REPETITIONS = 32


@triton.jit
def broadcast_lut(State, Ids, OutIds, M, N: tl.constexpr, MANUAL: tl.constexpr, FLAT: tl.constexpr):
    group = tl.program_id(1)
    cols = tl.arange(0, N)
    if FLAT:
        # A separate one-row-per-program control removes the loop entirely.
        row = tl.program_id(0)
        values = tl.load(State + tl.load(Ids + group * N + cols))
        dest = tl.load(OutIds + (group * M + row) * N + cols)
        tl.store(State + dest, values + row.to(tl.float32))
        return
    if MANUAL:
        cached = tl.load(State + tl.load(Ids + group * N + cols))
    for row in tl.range(tl.program_id(0), M, tl.num_programs(0)):
        if MANUAL:
            values = cached
        else:
            ids = tl.load(Ids + group * N + cols)
            values = tl.load(State + ids)
        dest = tl.load(OutIds + (group * M + row) * N + cols)
        tl.store(State + dest, values + row.to(tl.float32))


def prepare(seed):
    torch.manual_seed(seed)
    count = GROUPS * WIDTH
    # Partition a permutation of the entire allocation. Every output has
    # exactly one writer, and no lookup entry is ever a destination.
    perm = torch.randperm(count * (ROWS + 1), device="cuda", dtype=torch.int32)
    ids = perm[:count].view(GROUPS, WIDTH).clone()
    out = perm[count:].view(GROUPS, ROWS, WIDTH).clone()
    # Even one row per program defeats an interval disjointness guard.
    # Each persistent program's write hull contains every one of its rows.
    lo = torch.maximum(ids.amin(1, keepdim=True), out.amin(2))
    hi = torch.minimum(ids.amax(1, keepdim=True), out.amax(2))
    min_overlap = (hi - lo + 1).min().item()
    assert min_overlap > 0
    initial = torch.full(perm.shape, -1.0, device="cuda", dtype=torch.float32)
    initial[ids] = torch.randint(1, 1025, ids.shape, device="cuda").float()
    expected = initial.clone()
    # All values and sums are small positive integers, exactly representable.
    expected[out] = initial[ids][:, None, :] + torch.arange(ROWS, device="cuda")[None, :, None]
    return (initial.clone(), ids, out), initial, expected, min_overlap


def check_ir(kernel, mode):
    """The gather is the only FP32 load. Each destination load stays in its loop."""
    events = []
    for line in kernel.asm["ttgir"].splitlines():
        if "tt.load " in line:
            events.append("state" if "ptr<f32>" in line else "index")
        elif "scf.if " in line:
            events.append("if")
        elif "} else {" in line:
            events.append("else")
        elif "scf.for " in line:
            events.append("for")
        elif "tt.store " in line:
            events.append("store")
    slow = ["for", "index", "state", "index", "store"]
    fast = ["index", "state", "for", "index", "store"]
    expected = {"base": slow, "manual": fast, "drf": ["if", *fast, "else", *slow], "flat": slow[1:]}
    assert events == expected[mode], (mode, events)
    return events


def compile_all(inputs, output):
    kernels, evidence = {}, {}
    for warps in WARPS:
        for mode in MODES:
            name = f"{mode}.w{warps}"
            k = broadcast_lut.warmup(*inputs, ROWS, WIDTH, mode == "manual", mode == "flat", grid=(ROWS, GROUPS, 1),
                                     num_warps=warps, enable_drf_licm=mode == "drf", **common.BASE_OPTIONS)
            k._init_handles()
            common.retain(output, {"id": "lut"}, name, k)
            assert "tt.experimental_" not in str(k.src.attrs)
            assert k.metadata.enable_drf_licm == (mode == "drf")
            evidence[name] = dict(**common.resources(k), events=check_ir(k, mode))
            kernels[name] = k
        assert kernels[f"base.w{warps}"].asm["ttir"] == kernels[f"drf.w{warps}"].asm["ttir"]
    return kernels, evidence


def measure(data, kernels, names, seed, rounds):
    inputs, initial, expected, min_overlap = data
    state, ids, out = inputs
    original_ids, original_out = ids.clone(), out.clone()
    calls = {}
    for name in names:
        variant, grid = name.split(".g")
        launch = kernels[variant][(int(grid), GROUPS, 1)]
        args = (*inputs, ROWS, WIDTH, variant.startswith("manual."), variant.startswith("flat."))
        calls[name] = lambda run=launch, args=args: run(*args)
        state.copy_(initial)
        calls[name]()
        assert torch.equal(state, expected), name
        assert torch.equal(ids, original_ids) and torch.equal(out, original_out), name
    # The lookup slots never change. Replays overwrite every destination with
    # the same value, so no reset is needed inside the measured CUDA graphs.
    timing = common.measure(calls, REPETITIONS, rounds, seed + 1)
    assert torch.equal(state, expected)
    assert torch.equal(ids, original_ids) and torch.equal(out, original_out)
    return dict(seed=seed, min_row_hull_overlap_elements=min_overlap, exact=list(calls), timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    data = prepare(SCREEN_SEED)
    kernels, evidence = compile_all(data[0], output)
    names = [f"{variant}.g{grid}" for variant in kernels for grid in GRIDS
             if not variant.startswith("flat.") or grid == ROWS]
    screen = measure(data, kernels, names, SCREEN_SEED, rounds=5)
    medians = screen["timing"]["median_us"]
    best = {mode: min((n for n in names if n.startswith(mode + ".")), key=medians.get) for mode in MODES}
    print("Independent selections", best, flush=True)
    # Compare all variants at the baseline's best persistent launch as well.
    persistent = min((n for n in names if n.startswith("base.") and not n.endswith(f".g{ROWS}")), key=medians.get)
    same = {mode: persistent.replace("base.", mode + ".") for mode in ("base", "drf", "manual")}
    native_hash = common.sha(native.__file__)
    report = dict(device=torch.cuda.get_device_name(), triton=triton.__version__, torch=torch.__version__,
                  source_sha256=common.sha(__file__), shape=[GROUPS, ROWS, WIDTH], repetitions=REPETITIONS,
                  native_sha256=native_hash, evidence=evidence, screen=screen, selection=best,
                  persistent=same, confirmations=[])
    for seed in TEST_SEEDS:
        run = measure(prepare(seed), kernels, sorted(set(best.values()) | set(same.values())), seed, rounds=15)
        samples = run["timing"]["samples_us"]
        run["speedup"] = {
            prefix + mode: statistics.median(a / b for a, b in zip(samples[choice["base"]], samples[choice[mode]]))
            for prefix, choice in (("", best), ("persistent_", same))
            for mode in ("drf", "manual")
        }
        run["speedup"]["drf_vs_flat"] = statistics.median(
            a / b for a, b in zip(samples[best["flat"]], samples[best["drf"]]))
        report["confirmations"].append(run)
        print(seed, run["speedup"], flush=True)
    report["median_speedup"] = {mode: statistics.median(r["speedup"][mode] for r in report["confirmations"])
                                for mode in report["confirmations"][0]["speedup"]}
    assert native_hash == common.sha(native.__file__)
    common.write(output / "results.json", report)
    print("Median speedup over tuned baseline", report["median_speedup"])


if __name__ == "__main__":
    main()
