"""Validate the saved NCU exports and summarize pairs without a GPU."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path
from statistics import median, quantiles

import scratch_profile as p


def load(folder, group):
    text = csv_text(folder, group)
    meta = json.loads((folder / f"{group}.json").read_text())
    if meta["script_sha256"] != hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest():
        raise ValueError("profile driver changed")
    if "==ERROR==" in text:
        raise ValueError(f"NCU reported an error in {group}")
    reader = csv.DictReader(io.StringIO(text[text.index('"ID",'):]))
    next(reader)  # units
    records = {}
    passes = set()
    for line, (label, name, seed, pair, mode, row) in zip(reader, p.plan(group), strict=True):
        tag, kernel = line["Kernel Name"].split("/", 1)
        variant = row["variants"][mode]
        if tag != label or not (kernel == row["kernel"] or kernel.startswith(row["kernel"] + "_")):
            raise ValueError((line["Kernel Name"], label, row["kernel"]))
        expected = dict(launch__grid_dim_x=row["grid"], launch__grid_dim_y=1, launch__grid_dim_z=1,
                        launch__block_size=row["warps"] * 32, launch__registers_per_thread=variant["registers"],
                        launch__shared_mem_per_block_dynamic=variant["shared_bytes"])
        for key, value in expected.items():
            if int(line[key].split()[0]) != value:
                raise ValueError((label, key, line[key], value))
        passes.add(int(line["profiler__replayer_passes"].split()[0]))
        sample = {key: line[key] for key in p.GROUPS[group]}
        records.setdefault(name, {}).setdefault((seed, pair), {})[mode] = sample
    if passes != {text.count("Connected to process")}:
        raise ValueError(f"inconsistent replay count in {group}")
    return passes.pop(), records


def spread(xs):
    lo, hi = quantiles(xs, n=10, method="inclusive")[::8]
    return dict(p10=lo, median=median(xs), p90=hi)


def measures(raw, warps):
    values = {k: int(v) for k, v in raw.items()}
    values.update(barrier_wait_per_warp=values[p.PREFIX + "barrier.sum"] / warps,
                  barrier_pct=100 * values[p.PREFIX + "barrier.sum"] / values["smsp__warps_active.sum"],
                  issue_pct=100 * values["smsp__issue_active.sum"] / values["smsp__cycles_active.sum"])
    if values.get("smsp__warps_launched.sum", warps) != warps:
        raise ValueError("unexpected warps launched")
    return values


def analyze(pairs, warps):
    result = {}
    samples = [{mode: measures(v[mode], warps) for mode in ("off", "on")} for v in pairs.values()]
    for key in samples[0]["off"]:
        off, on = [[r[mode][key] for r in samples] for mode in ("off", "on")]
        delta = [b - a for a, b in zip(off, on, strict=True)]
        ratios = [100 * (b - a) / a for a, b in zip(off, on, strict=True) if a]
        by_seed = {seed: median(d for (s, _), d in zip(pairs, delta, strict=True) if seed == s) for seed in p.SEEDS}
        result[key] = dict(off=spread(off), on=spread(on), delta=spread(delta),
                           pct_change=spread(ratios) if len(ratios) == len(delta) else None,
                           pairs_lower=sum(d < 0 for d in delta), delta_by_seed=by_seed)
    return dict(pairs=len(samples), metrics=result)


def score(folder):
    report = {}
    for group in ("core", "detail", "opcode"):
        count, records = load(folder, group)
        cases = {}
        for name, row in zip(p.CASES, p.reference(11), strict=True):
            warps = row["grid"] * row["warps"]
            if group != "opcode":
                cases[name] = analyze(records[name], warps)
                continue
            cases[name] = {}
            for mode, raw in records[name][(11, 0)].items():
                field = raw["sass__inst_executed_per_opcode"]
                total = int(field.split()[0])
                opcodes = {op: int(n) for op, n in re.findall(r"(\w+): (\d+)", field)}
                if sum(opcodes.values()) != total:
                    raise ValueError(f"opcode total mismatch for {name} {mode}")
                for g in ("core", "detail"):
                    measured = report[g]["cases"][name]["metrics"]["smsp__inst_executed.sum"][mode]
                    if measured["median"] != total:
                        raise ValueError(f"execution count mismatch for {name} {mode}")
                cases[name][mode] = dict(warps=warps, instructions=total, bar=opcodes["BAR"],
                                         static_bar_sync=row["variants"][mode]["bar_sync"])
        report[group] = dict(passes=count, cases=cases)
    return report


def csv_text(folder, name):
    path = folder / f"{name}.csv"
    if path.is_file():
        return path.read_text()
    with gzip.open(path.with_suffix(".csv.gz"), "rt") as file:
        return file.read()


def sass_tables(text):
    chunks = text.split('"Kernel Name",')[1:]
    for chunk in chunks:
        lines = csv.reader(io.StringIO(chunk))
        kernel = next(lines)[0]
        keys = next(lines)[2:]
        instructions = {}
        for fields in lines:
            if not fields:
                continue
            address, op, *counts = fields
            if not instructions:
                start = int(address, 16)
            offset = int(address, 16) - start
            instructions[offset] = (op.strip(), dict(zip(keys, map(int, counts), strict=True)))
        yield kernel, instructions


def sample_sites(folder, name, interval, region):
    reader = csv.DictReader(io.StringIO(csv_text(folder, name + "-raw")))
    next(reader)
    source = sass_tables(csv_text(folder, name + "-sass"))
    jobs = (j for j in p.plan("core") if j[1] == name)
    result = {}
    for row, (kernel, insts), (label, _, _, _, mode, ref) in zip(reader, source, jobs, strict=True):
        if row["Kernel Name"] != label + "/" + kernel or not kernel.startswith(ref["kernel"]):
            raise ValueError((label, kernel))
        if (int(row["smsp__pcsamp_interval_cycles"]) != interval or int(row["smsp__pcsamp_dropped_bytes"])
                or int(row["smsp__pcsamp_buffer_overflow"])):
            raise ValueError(f"sampling interval mismatch or data loss in {label}")
        if sum("BAR.SYNC" in op for op, _ in insts.values()) != ref["variants"][mode]["bar_sync"]:
            raise ValueError(f"unexpected disassembly in {label}")
        stats = result.setdefault(mode, {})
        for metric in insts[0][1]:
            total = sum(counts[metric] for _, counts in insts.values())
            if total != int(row[metric]):
                raise ValueError(f"sample totals disagree in {label} for {metric}")
            short = metric.removeprefix("smsp__pcsamp_").removeprefix("warps_issue_stalled_")
            stats.setdefault(short, Counter())
            for pc, (_, counts) in insts.items():
                stats[short][pc] += counts[metric]
    report = {}
    for mode, stats in result.items():
        report[mode] = {}
        for key, counts in stats.items():
            sites = {hex(pc): count for pc, count in sorted(counts.items()) if pc >= region and count}
            report[mode][key] = dict(total=counts.total(), region=sum(sites.values()), sites=sites)
    return dict(interval=interval, region_start=hex(region), counts=report)


def write_or_check(path, data):
    text = json.dumps(data, indent=2) + "\n"
    if path.is_file():
        if path.read_text() != text:
            raise ValueError(f"mismatch for {path.name}")
    else:
        path.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = score(args.folder)
    write_or_check(args.folder / "summary.json", report)
    if any(args.folder.glob("*-sass.csv*")):
        samples = {"matmul": sample_sites(args.folder, "matmul", 512, 0x45a0),
                   "layer": sample_sites(args.folder, "layer", 64, 0x7a0)}
        write_or_check(args.folder / "samples.json", samples)
    for name in p.CASES:
        ops = report["opcode"]["cases"][name]
        wait = report["core"]["cases"][name]["metrics"]["barrier_wait_per_warp"]
        print(name, f'{ops["off"]["bar"]} -> {ops["on"]["bar"]} warp BAR instructions, '
                    f'{wait["off"]["median"]:.2f} -> {wait["on"]["median"]:.2f} wait cycles per warp, '
                    f'paired change {wait["pct_change"]["median"]:+.2f}%')


if __name__ == "__main__":
    main()
