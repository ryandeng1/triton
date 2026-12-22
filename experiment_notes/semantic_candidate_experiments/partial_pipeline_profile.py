#!/usr/bin/env python3
"""Profile the exact cubins from a completed --shared-body-study timing run.

    python partial_pipeline_profile.py --study /tmp/panel-shared

Run separately from CUDA event timings. Each application replay warms the
selected kernel before profiling it. The CSV contains the original counters.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys


METRICS = [
    "sm__icc_requests.sum", "sm__icc_requests_lookup_miss.sum",
    "sm__icc_requests_lookup_miss_tag_miss.sum", "sm__icc_request_hit_rate.pct",
    "smsp__inst_executed.sum", "smsp__warps_eligible.avg.per_cycle_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active", "launch__registers_per_thread",
    "launch__occupancy_limit_registers", "smsp__warps_active.sum",
] + [f"smsp__warp_issue_stalled_{kind}_per_warp_active.pct" for kind in (
    "no_instruction", "long_scoreboard", "short_scoreboard", "branch_resolving",
    "wait", "barrier", "not_selected", "math_pipe_throttle")]
WARMUPS = 8


def plan(study):
    env = json.loads((study / "environment.json").read_text())
    assert env["shared_body_study"] and not env["baseline_only"] and not env["screen_only"]
    records = json.loads((study / "summary.json").read_text())["records"]
    for record in records:
        case = record["id"]
        for seed in env["confirmation_seeds"]:
            # Same order in every application replay, shuffled within each input.
            names = sorted(record["evidence"])
            random.Random(seed).shuffle(names)
            for name in names:
                label = f"panel_{case}.{name}.{seed}"
                yield label, case, seed, name, env["families"][name.split(".")[0]], record["evidence"][name]


def launch(study):
    import torch
    import partial_pipeline_experiment as p

    torch.set_num_threads(4)
    previous = None
    for label, case, seed, name, options, expected in plan(study):
        if previous != (case, seed):
            args, grid, _ = p.arguments(case, p.prepare(case, seed))
            previous = (case, seed)
        kernel = p.source._panel_solve_kernel.warmup(*args, grid=grid, num_warps=expected["warps"], **options)
        assert hashlib.sha256(kernel.asm["cubin"]).hexdigest() == expected["cubin_sha256"], label
        assert list(grid) == expected["grid"]
        run = kernel[grid]
        for _ in range(WARMUPS):
            run(*args)
        torch.cuda.synchronize()
        with torch.cuda.nvtx.range(label):
            run(*args)
        torch.cuda.synchronize()


def summarize(study, path):
    text = path.read_text()
    table = csv.DictReader(io.StringIO(text[text.index('"ID",'):]))
    units = next(table)
    rows = list(table)
    jobs = list(plan(study))
    assert len(rows) == len(jobs), (len(rows), len(jobs))
    samples = {}
    for row, (label, case, seed, name, _, expected) in zip(rows, jobs):
        assert row["Kernel Name"] == label + "/_panel_solve_kernel", row["Kernel Name"]
        assert int(row["launch__registers_per_thread"]) == expected["registers"], label
        assert int(row["launch__block_size"]) == expected["warps"] * 32, label
        assert [int(row[f"launch__grid_dim_{axis}"]) for axis in "xyz"] == expected["grid"], label
        sample = {m: float(row[m].replace(",", "")) for m in METRICS}
        samples.setdefault(f"{case}.{name}", {})[seed] = sample
    medians = {k: {m: median(s[m] for s in values.values()) for m in METRICS} for k, values in samples.items()}
    return dict(launches=len(rows), units={m: units[m] for m in METRICS}, medians=medians)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--launch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.launch:
        launch(args.study)
        return
    output = args.study / "profile"
    output.mkdir()
    path = output / "counters.csv"
    flags = ["--replay-mode", "application", "--nvtx", "--nvtx-include", "regex:panel_.*/",
             "--print-nvtx-rename", "kernel", "--clock-control", "none", "--cache-control", "none",
             "--metrics", ",".join(METRICS), "--csv", "--page", "raw", "--print-units", "base"]
    version = subprocess.check_output(["ncu", "--version"], text=True).strip()
    subprocess.run(["ncu", *flags, "--log-file", str(path), sys.executable, "-B", __file__,
                    "--study", str(args.study), "--launch"], check=True)
    report = summarize(args.study, path)
    report.update(ncu=version, flags=flags, warmups=WARMUPS, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {report['launches']} profiled launches.")


if __name__ == "__main__":
    main()
