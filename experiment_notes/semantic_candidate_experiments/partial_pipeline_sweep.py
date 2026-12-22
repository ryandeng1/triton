#!/usr/bin/env python3
"""Vary only the launch grid of the profiled one-warp FP32 kernels.

    python partial_pipeline_sweep.py --study /tmp/panel-shared

Launch a prefix of the 256 matrices. In the solve-only control, omit the
extra grid.y programs that copy coefficients. The solve never uses this copy.
Then separately test a 128-register cap for all three variants at full batch.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import median

import torch

import partial_pipeline_experiment as panel

SEEDS = (61861, 73013, 86291)
FAMILIES = panel.study_families(shared_body=True)
CASES = ("f32_n128_k8", "f32_n95_k8")


def capacities(study):
    """Compute whole matrices whose solver blocks could reside concurrently."""
    text = (study / "profile" / "counters.csv").read_text()
    rows = csv.DictReader(io.StringIO(text[text.index('"ID",'):]))
    next(rows)  # units
    limits = {case: {} for case in CASES}
    for row in rows:
        label = row["Kernel Name"].partition("/")[0].removeprefix("panel_")
        case, family, warps, _ = label.split(".")
        if case not in limits or warps != "w1":
            continue
        sms = int(row["device__attribute_multiprocessor_count"])
        assert sms == torch.cuda.get_device_properties(0).multi_processor_count
        blocks = min(int(v) for k, v in row.items() if k.startswith("launch__occupancy_limit_"))
        k = panel.CASES[case][2]
        value = dict(sms=sms, blocks_per_sm=blocks, matrices=sms * blocks // k)
        assert limits[case].setdefault(family, value) == value
    assert all(set(v) == set(FAMILIES) for v in limits.values())
    return limits


def sweep(case, seed, evidence, sizes):
    data = panel.prepare(case, seed)
    a, b, x, copy, storage, reference = data
    a0, b0 = a.clone(), b.clone()
    args, grid, _ = panel.arguments(case, data)
    kernels = {}
    for family, options in FAMILIES.items():
        kernel = panel.source._panel_solve_kernel.warmup(*args, grid=grid, num_warps=1, **options)
        assert hashlib.sha256(kernel.asm["cubin"]).hexdigest() == evidence[family + ".w1"]["cubin_sha256"]
        kernels[family] = kernel
    kernels["base"][grid](*args)
    atol, rtol = panel.TOL[a.dtype]
    torch.testing.assert_close(x.double(), reference, atol=atol, rtol=rtol)
    expected = x.mT.clone().view(torch.uint8)
    order = sizes.copy()
    random.Random(seed).shuffle(order)
    samples = {}
    for size in order:
        calls = {}
        for family, kernel in kernels.items():
            for mode, width in (("full", grid[1]), ("solve", b.shape[-1])):
                run = kernel[(size, width, 1)]
                x.fill_(panel.GUARD)
                copy.fill_(panel.GUARD)
                run(*args)
                assert torch.equal(x[:size].mT.view(torch.uint8), expected[:size])
                assert torch.all(x[size:] == panel.GUARD)
                copied = size if mode == "full" else 0
                assert torch.equal(copy[:copied], a0[:copied])
                assert torch.all(copy[copied:] == panel.GUARD)
                calls[f"{family}.{mode}"] = lambda launch=run: launch(*args)
        samples[size] = panel.common.measure(calls, panel.REPEATS, panel.CONFIRM_ROUNDS, seed + size)
        assert torch.equal(a, a0) and torch.equal(b, b0)
        for buf in storage:
            assert torch.all(buf[:128] == panel.GUARD) and torch.all(buf[-128:] == panel.GUARD)
    return samples


def register_control(case, evidence):
    """Try matching the FP32 N=128 baseline register count and measure spills."""
    args, grid, signature = panel.arguments(case, panel.prepare(case, panel.SCREEN))
    builds, code = {}, {}
    for family, options in FAMILIES.items():
        for cap in (None, 128):
            name = family + ("_128" if cap else "") + ".w1"
            flags = dict(options, maxnreg=cap) if cap else options
            kernel = panel.source._panel_solve_kernel.warmup(*args, grid=grid, num_warps=1, **flags)
            kernel._init_handles()
            builds[name] = kernel
            assert kernel.asm["ttir"] == builds["base.w1"].asm["ttir"]
            code[name] = dict(**panel.common.resources(kernel), options=flags,
                              text_bytes=panel.text_bytes(kernel.asm["cubin"]))
            if not cap:
                assert code[name]["cubin_sha256"] == evidence[name]["cubin_sha256"]
    trials = [panel.trial(case, (builds, grid, signature), panel.prepare(case, seed), seed, list(builds))
              for seed in SEEDS]
    times = {n: median(t["timing"]["median_us"][n] for t in trials) for n in builds}
    return dict(code=code, median_us=times, trials=trials)


def plot(path, summary):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey="row", layout="constrained")
    sizes = summary["sizes"]
    for row, case in enumerate(CASES):
        for col, mode in enumerate(("full", "solve")):
            ax = axes[row][col]
            for family, label, color in (("base", "Baseline", "#32455C"), ("prefetch", "Duplicated", "#BD4A14"),
                                         ("shared", "Shared", "#00756C")):
                ys = [summary["median_us"][case][n][f"{family}.{mode}"] for n in sizes]
                ax.plot(sizes, ys, color=color, label=label, marker=".", linewidth=2)
            ticks = [v["matrices"] for v in summary["capacity"][case].values() if v["matrices"] <= max(sizes)]
            for limit in sorted(set(ticks)):
                ax.axvline(limit, color="#78828D", linestyle="--", linewidth=1, zorder=0)
            ax.set_xticks(sorted({64, 104, 184, 256, *ticks}))
            ax.set_title(f"N = {panel.CASES[case][1]}    /    " + ("Solve and copy" if col == 0 else "Solve only"))
            ax.grid(axis="y", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("Time (µs)")
            if row == 1:
                ax.set_xlabel("Matrices per launch")
    axes[0][0].legend(loc="upper left", frameon=False)
    fig.suptitle("B200 triangular solve    /    FP32, eight right-hand sides, one warp", fontsize=15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    study = parser.parse_args().study
    torch.set_num_threads(4)
    limits = capacities(study)
    sizes = set(range(64, panel.BATCH + 1, 8))
    for group in limits.values():
        for limit in group.values():
            sizes.update(limit["matrices"] + delta for delta in (-4, -1, 0, 1, 2, 4))
    sizes = sorted(n for n in sizes if 64 <= n <= panel.BATCH)
    records = {r["id"]: r["evidence"] for r in json.loads((study / "summary.json").read_text())["records"]}
    result = dict(capacity=limits, sizes=sizes, seeds=SEEDS, graph_repeats=panel.REPEATS,
                  rounds=panel.CONFIRM_ROUNDS, median_us={}, script_sha256=panel.common.sha(__file__))
    for case in CASES:
        trials = [sweep(case, seed, records[case], sizes) for seed in SEEDS]
        raw = json.dumps(trials).encode()
        (study / f"sweep_{case}.json.gz").write_bytes(gzip.compress(raw, mtime=0))
        result["median_us"][case] = {
            size: {key: median(t[size]["median_us"][key] for t in trials) for key in trials[0][size]["median_us"]}
            for size in sizes
        }
        print(case, "validated", len(sizes), "batch sizes", flush=True)
    panel.common.write(study / "sweep.json", result)
    plot(study / "sweep.png", result)
    panel.common.write(study / "register_control.json", {case: register_control(case, records[case]) for case in CASES})


if __name__ == "__main__":
    main()
