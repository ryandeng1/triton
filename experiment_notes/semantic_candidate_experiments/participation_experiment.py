#!/usr/bin/env python3
"""Compare participation-based selection against whole-grid rules and timing.

    python participation_experiment.py --output /tmp/participant-study

The selector sees compiler and device metadata plus the concrete launch. The
host's knowledge of the solver mapping is used solely to verify inferred counts.
"""

import argparse
import gzip
import json
import math
from pathlib import Path
import random
from statistics import median

import torch
import triton
from triton._C import libtriton
from triton.experimental.semantic_contracts import native, prefetch

import partial_pipeline_experiment as panel
import rwkv_participation as rwkv

common = panel.common
SEEDS = (157007, 157013, 157019)
SCREEN, SCREEN_ROUNDS = 145007, 7
GRIDS = (73, 115, 139, 151, 171, 197, 213, 225, 237, 251)
NEW = {
    "f32_n111_k5": (torch.float32, 111, 5, True),
    "f32_n80_k11": (torch.float32, 80, 11, False),
    "f64_n119_k5": (torch.float64, 119, 5, True),
}
SEEN = ("f32_n128_k8", "f32_n95_k8")
ROUNDS, REPEATS = 13, 8


def controls(info):
    """Apply the same candidate availability, peer checks and tie break."""
    variants = info["variants"]
    base = variants["base"]

    def choose(accept):
        if not info["lookahead_loads"]:
            return "base"
        eligible = [n for n, v in variants.items() if n != "base" and not v["spills"] and accept(v)]
        return max(eligible, key=lambda n: (variants[n]["capacity"], n == "shared"), default="base")

    return dict(participants=info["selected"],
                licm=choose(lambda v: v["capacity"] >= base["capacity"] or v["grid_waves"] == 1),
                grid_waves=choose(lambda v: v["grid_waves"] <= base["grid_waves"]),
                always_prefetch="prefetch" if "prefetch" in variants else "base",
                always_shared="shared" if "shared" in variants else "base")


def prepare(case, seed):
    if case in rwkv.CASES:
        fn, args, grid, validate = rwkv.prepare(case, seed)
        return fn, args, grid, args[4:7], lambda size: validate()
    data = panel.prepare(case, seed)
    args, grid, _ = panel.arguments(case, data)
    a, b, x, copy, buffers, ref = data
    originals = a.clone(), b.clone()

    def validate(size):
        atol, rtol = panel.TOL[a.dtype]
        torch.testing.assert_close(x[:size].double(), ref[:size], atol=atol, rtol=rtol)
        assert torch.equal(copy[:size], originals[0][:size])
        assert torch.equal(a, originals[0]) and torch.equal(b, originals[1])
        for buf in buffers:
            assert torch.all(buf[:128] == panel.GUARD) and torch.all(buf[-128:] == panel.GUARD)
        assert torch.isnan(x[size:]).all() and torch.isnan(copy[size:]).all()
        return (x[:size].double() - ref[:size]).abs().max().item()

    return panel.source._panel_solve_kernel, args, grid, (x, copy), validate


def decide(case):
    fn, args, grid, _, _ = prepare(case, SEEDS[0])
    warps = 4 if case in rwkv.CASES else 1
    plan = native.compile_drf_prefetch(fn, args, grid=grid, options={"num_warps": warps})
    code = {n: common.resources(k) for n, k in plan.candidates.items()}
    assert all(k.asm["ttir"] == plan.candidates["base"].asm["ttir"] for k in plan.candidates.values())
    launches = []
    sizes = [grid[0]]
    if case in SEEN or case in NEW:
        sizes.extend(GRIDS)
    for size in sizes:
        actual = (size, *grid[1:])
        info = plan.report(actual)
        if case in rwkv.CASES:
            assert info["trips"] == rwkv.CASES[case][1] and info["participants"] == size
            group = "rwkv"
        else:
            _, n, k, _ = panel.CASES[case]
            if k > 1:
                assert info["participants"] == size * k and info["trips"] == triton.cdiv(n, args[15])
            else:
                assert info["selected"] == "base" and not info["facts"]
            group = "new_shapes" if case in NEW else ("new_grids" if size != grid[0] else "original")
        launches.append(dict(case=case, group=group, grid=actual, decision=info, choices=controls(info)))
    return plan, code, launches


def trial(plan, row, setup, seed):
    _, args, _, outputs, validate = setup
    grid = row["grid"]
    size = grid[0]
    calls = {name: (lambda run=kernel[grid]: run(*args)) for name, kernel in plan.candidates.items()}
    checks = {}
    # Independently validate the public dispatch path, including grid rebinding.
    for name, run in [*calls.items(), ("dispatch", lambda: plan(*args, grid=grid))]:
        for buf in outputs:
            buf.fill_(float("nan"))
        run()
        error = validate(size)
        bits = [v[:size].contiguous().view(-1).view(torch.uint8) for v in outputs]
        if name == "base":
            expected = [v.clone() for v in bits]
        assert all(torch.equal(v, b) for v, b in zip(bits, expected)), (row["case"], size, name)
        checks[name] = error
    timing = common.measure(calls, REPEATS, ROUNDS, seed + size)
    validate(size)
    return dict(seed=seed, checks=checks, timing=timing)


def screen(plan, row, setup):
    """Separate replay-safe benchmark diagnostic. The runtime never does this."""
    _, args, _, outputs, validate = setup
    names = row["decision"]["shortlist"]
    if len(names) == 1:
        return "base", None
    for buf in outputs:
        buf.fill_(float("nan"))
    grid = row["grid"]
    calls = {name: (lambda run=plan.candidates[name][grid]: run(*args)) for name in names}
    timing = common.measure(calls, REPEATS, SCREEN_ROUNDS, SCREEN + grid[0])
    validate(grid[0])
    times = timing["median_us"]
    best = min(times, key=times.get)
    return (best if times["base"] / times[best] >= 1.02 else "base"), timing


def summarize(row, trials):
    times = {name: median(t["timing"]["median_us"][name] for t in trials) for name in row["decision"]["variants"]}
    winners = dict(**row["choices"], fastest=min(times, key=times.get))
    ratios = {}
    for policy, choice in winners.items():
        ratios[policy] = []
        for run in trials:
            samples = run["timing"]["samples_us"]
            ratios[policy].append(median(x / y for x, y in zip(samples["base"], samples[choice])))
    return dict(**row, median_us=times, fastest=winners["fastest"], paired=ratios,
                speedup={name: median(scores) for name, scores in ratios.items()})


def aggregate(rows):
    out = {}
    for group in sorted({r["group"] for r in rows}):
        sample = [r for r in rows if r["group"] == group]
        stats = {}
        for name in rows[0]["speedup"]:
            ratios = [r["speedup"][name] for r in sample]
            stats[name] = dict(geomean=math.exp(sum(map(math.log, ratios)) / len(sample)), worst=min(ratios),
                               best=max(ratios), gains=sum(r > 1.02 for r in ratios), losses=sum(r < .98 for r in ratios))
        out[group] = dict(launches=len(sample), stats=stats)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    panel.CASES.update(NEW)
    sources = {}
    for f in ("provenance.json", "rwkv_provenance.json"):
        folder = Path(__file__).parent / "vendor/partial_pipeline"
        pin = json.loads((folder / f).read_text())
        assert common.sha(folder / pin["local_file"]) == pin["local_sha256"]
        assert common.sha(folder / pin["license_path"]) == pin["license_sha256"]
        sources[pin["function"]] = pin
    scripts = [__file__, native.__file__, prefetch.__file__, panel.__file__, rwkv.__file__, common.__file__]
    common.write(output / "environment.json", dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                 triton=triton.__version__, cuda=torch.version.cuda, compiler=common.sha(libtriton.__file__),
                 scripts={Path(p).name: common.sha(p) for p in scripts}, sources=sources,
                 seeds=SEEDS, repeats=REPEATS, rounds=ROUNDS, grids=GRIDS,
                 screen=SCREEN, screen_rounds=SCREEN_ROUNDS, screen_min_speedup=1.02))
    plans, code, launches = {}, {}, []
    for case in [*panel.CASES, *rwkv.CASES]:
        plans[case], code[case], cases = decide(case)
        launches.extend(cases)
    # All analytic choices are fixed on disk before benchmarking any candidate.
    common.write(output / "decisions.json", dict(code=code, launches=launches))
    screens = []
    for row in launches:
        # Fresh outputs also let the validator check the unlaunched suffix.
        best, timing = screen(plans[row["case"]], row, prepare(row["case"], SCREEN))
        row["choices"]["screened"] = best
        screens.append(dict(case=row["case"], grid=row["grid"], selected=best, timing=timing))
    common.write(output / "screens.json", screens)
    results = [[] for _ in launches]
    for seed in SEEDS:
        cases = list(plans)
        rng = random.Random(seed)
        rng.shuffle(cases)
        for case in cases:
            setup = prepare(case, seed)
            indices = [i for i, r in enumerate(launches) if r["case"] == case]
            rng.shuffle(indices)
            for i in indices:
                results[i].append(trial(plans[case], launches[i], setup, seed))
        print("verified", len(launches), "launches at seed", seed, flush=True)
    rows = [summarize(row, trials) for row, trials in zip(launches, results)]
    (output / "samples.json.gz").write_bytes(gzip.compress(json.dumps(results).encode(), mtime=0))
    common.write(output / "summary.json", dict(groups=aggregate(rows), rows=rows))


if __name__ == "__main__":
    main()
