"""Evaluate the frozen prefetch selector on isolated upstream fixtures.

Only these explicitly reviewed fixtures are replayed. Never replay launches from
the workload census. Use a fresh TRITON_CACHE_DIR for cold compiler timings.
"""
import argparse
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path
import random
from statistics import geometric_mean, median
import time

import torch

import corpus_external
import corpus_pivots
import corpus_rotary
import corpus_sources
from corpus_capture import Census, PROTOCOL, compilations, describe, describe_kernel, environment, native, save
from participation_experiment import controls

SUITES = (corpus_pivots, corpus_external, corpus_rotary)
POLICY = json.loads(PROTOCOL.read_text())


def freeze(output, suites):
    """Discover all available variants and write the analytic decisions before timing."""
    env = environment(__file__, corpus_sources.__file__, *(suite.__file__ for suite in suites))
    env["sources"] = {suite.__name__: suite.PROVENANCE for suite in suites}
    save(output / "environment.json", env)
    rows, recipes, seen = [], {}, {}
    with compilations() as events:
        for suite in suites:
            for case, family in suite.cases().items():
                if case in recipes:
                    raise ValueError(f"duplicate case {case}")
                fn, args, grid, options, _, _ = suite.prepare(case, POLICY["screen_seed"])
                torch.cuda.synchronize()
                start = time.perf_counter()
                plan = native.compile_drf_prefetch(fn, args, grid=grid, options=options)
                build_us = (time.perf_counter() - start) * 1e6
                info = plan.report()
                binaries = {n: describe_kernel(k) for n, k in plan.candidates.items()}
                body = binaries["base"]["body"]
                if seen.setdefault(body, family) != family:
                    raise ValueError("the same kernel body cannot belong to multiple families")
                if any(k.asm["ttir"] != plan.candidates["base"].asm["ttir"] for k in plan.candidates.values()):
                    raise ValueError(f"input IR differs for {case}")
                recipes[case] = (suite, plan)
                rows.append(dict(case=case, family=family, project=suite.PROVENANCE["repository"],
                                 args=describe(args), options=options, build_us=build_us, binaries=binaries,
                                 decision=info, choices=dict(base="base", **controls(info)),
                                 # The LU kernels permute their matrices in place.
                                 repeats=1 if suite is corpus_pivots else 8))
    if len(suites) == 1 and suites[0].PROVENANCE["repository"] == "constructed":
        for first, second in zip(rows[::2], rows[1::2]):
            if first["decision"] != second["decision"] or first["binaries"] != second["binaries"]:
                raise ValueError("copy workload changed the binary or analytic selection")
            info = first["decision"]
            if info["participants"] * 4 != info["launched"]:
                raise ValueError("wrong inferred participation")
    save(output / "decisions.json.gz", dict(rows=rows, compilations=events))
    return rows, recipes


def measure(row, recipe, seed, rounds):
    suite, plan = recipe
    case = row["case"]
    fn, args, grid, options, reset, validate = suite.prepare(case, seed)
    if (describe(args) != row["args"] or tuple(grid) != plan.grid or options != row["options"]
            or fn is not plan.candidates["base"].src.fn):
        raise ValueError(f"specialization changed for {case}")
    calls = {name: (lambda run=k[plan.grid]: run(*args)) for name, k in plan.candidates.items()}
    for run in [*calls.values(), lambda: plan(*args)]:
        reset()
        run()
        validate()
    checks = len(calls) + 1
    if len(calls) == 1:
        return dict(seed=seed, checks=checks)

    graphs = {}
    reps = row["repeats"]
    for name, run in calls.items():
        reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(reps):
                run()
        graphs[name] = graph
        for _ in range(3):
            if reps == 1:
                reset()
            graph.replay()
        validate()
        checks += 1
    torch.cuda.synchronize()
    samples = {n: [] for n in calls}
    orders = []
    rng = random.Random(f"{seed}/{case}")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    t0 = time.perf_counter()
    for _ in range(rounds):
        order = list(calls)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            # Restore mutable storage on this stream before the start event.
            if reps == 1:
                reset()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / reps)
    wall_us = (time.perf_counter() - t0) * 1e6
    validate()
    return dict(seed=seed, checks=checks + 1, samples_us=samples, orders=orders, wall_us=wall_us)


def screen(samples, names):
    if len(names) == 1:
        return "base"
    times = {n: median(samples[n]) for n in names}
    best = min(names, key=times.get)
    return best if times["base"] / times[best] >= 1.02 else "base"


def filters(info):
    base = info["variants"]["base"]
    kept = {"participants": info["shortlist"], "grid_waves": ["base"], "licm": ["base"]}
    for n, v in info["variants"].items():
        if n == "base" or not info["lookahead_loads"] or v["spills"]:
            continue
        if v["grid_waves"] <= base["grid_waves"]:
            kept["grid_waves"].append(n)
        if v["capacity"] >= base["capacity"] or v["grid_waves"] == 1:
            kept["licm"].append(n)
    return kept


def score(row, pilot, trials):
    """The same shuffled pilot informs every shortlist. Only fresh trials score choices."""
    info = row["decision"]
    shortlists = filters(info)
    pilot_times = pilot["samples_us"]
    choices = dict(row["choices"], screened=screen(pilot_times, info["shortlist"]),
                   full_screen=screen(pilot_times, list(info["variants"])))
    samples = [t["samples_us"] for t in trials]
    paired = {n: [median(x / y for x, y in zip(s["base"], s[n])) for s in samples] for n in info["variants"]}
    ratios = {n: median(scores) for n, scores in paired.items()}
    choices["oracle"] = max(ratios, key=ratios.get)
    best = max(ratios.values())

    def retention(names):
        fastest = max(ratios[n] for n in names)
        return dict(kept=len(names), exact=int(fastest == best), near=int(fastest >= .98 * best),
                    device_us=sum(sum(pilot_times[n]) for n in names) * row["repeats"] if len(names) > 1 else 0)

    counts = {p: retention(ns) for p, ns in shortlists.items()}
    counts["full"] = retention(list(ratios))
    # Enumerate rather than sample. Always retain baseline and match the budget per case.
    subsets = [retention(["base", *ns]) for ns in combinations(
        [n for n in ratios if n != "base"], len(info["shortlist"]) - 1)]
    counts["random"] = {k: sum(s[k] for s in subsets) / len(subsets) for k in subsets[0]}
    base = info["variants"]["base"]
    waves = {}
    for n, v in info["variants"].items():
        if n == "base":
            continue
        if info["lookahead_loads"] is None:
            group = "unknown"
        elif info["lookahead_loads"] == 0:
            group = "no_opportunity"
        else:
            group = "extra" if v["waves"] > base["waves"] else "same" if v["waves"] == base["waves"] else "fewer"
        waves[n] = group
    return dict(case=row["case"], family=row["family"], project=row["project"], choices=choices,
                median_us={n: median(median(s[n]) for s in samples) for n in ratios}, waves=waves, paired=paired,
                speedup={p: ratios[n] for p, n in choices.items()}, filters=counts)


def summarize(rows):
    families = sorted({r["family"] for r in rows})
    stats = {}
    for policy in rows[0]["speedup"]:
        values = [r["speedup"][policy] for r in rows]
        per_family = [geometric_mean(r["speedup"][policy] for r in rows if r["family"] == f) for f in families]
        stats[policy] = dict(geomean=geometric_mean(values), balanced=geometric_mean(per_family),
                             worst=min(values), best=max(values), gains=sum(x > 1.02 for x in values),
                             losses=sum(x < .98 for x in values),
                             regret=geometric_mean(r["speedup"]["oracle"] / r["speedup"][policy] for r in rows),
                             choices=Counter(r["choices"][policy] for r in rows))
    counts = {p: {k: sum(r["filters"][p][k] for r in rows) for k in f} for p, f in rows[0]["filters"].items()}
    waves = {}
    for group in sorted({g for r in rows for g in r["waves"].values()}):
        values = [median(r["paired"][n]) for r in rows for n, g in r["waves"].items() if g == group]
        waves[group] = dict(count=len(values), worst=min(values), best=max(values),
                            gains=sum(x > 1.02 for x in values), losses=sum(x < .98 for x in values))
    for policy, metrics in stats.items():
        metrics["within_2pct"] = sum(r["speedup"][policy] >= .98 * r["speedup"]["oracle"] for r in rows)
        metrics["balanced_regret"] = stats["oracle"]["balanced"] / metrics["balanced"]
    return dict(cases=len(rows), stats=stats, filters=counts, waves=waves)


def rescore(output):
    with gzip.open(output / "decisions.json.gz") as f:
        rows = json.load(f)["rows"]
    with gzip.open(output / "samples.json.gz") as f:
        data = json.load(f)
    pilot_choices = json.loads((output / "screens.json").read_text())
    results = []
    for row in rows:
        runs = data[row["case"]]
        if [t["seed"] for t in runs] != [POLICY["screen_seed"], *POLICY["confirmation_seeds"]]:
            raise ValueError(f"unexpected seeds in {row['case']}")
        if len(row["binaries"]) == 1:
            continue
        for i, run in enumerate(runs):
            expected = POLICY["confirmation_rounds" if i else "screen_rounds"]
            if (set(run["samples_us"]) != set(row["binaries"])
                    or any(len(s) != expected or min(s) <= 0 for s in run["samples_us"].values())
                    or len(run["orders"]) != expected
                    or any(sorted(o) != sorted(row["binaries"]) for o in run["orders"])):
                raise ValueError(f"missing or invalid samples in {row['case']}")
        result = score(row, runs[0], runs[1:])
        for p in ("screened", "full_screen"):
            if result["choices"][p] != pilot_choices[row["case"]][p]:
                raise ValueError("pilot decision changed during confirmation")
        results.append(result)
    groups = {key: summarize([r for r in results if r[field] == key])
              for field in ("family", "project") for key in sorted({r[field] for r in results})}
    active = [r for r in results if any(g in ("fewer", "same", "extra") for g in r["waves"].values())]
    if active:
        groups["known_opportunity"] = summarize(active)
    groups["all"] = summarize(results)
    return dict(checks=sum(t["checks"] for runs in data.values() for t in runs), groups=groups, rows=results)


def check_capture(suites):
    """Exercise both hooks, including cached, repeated and callable-grid launches."""
    census = Census()
    with compilations() as events:
        for suite in suites:
            for case in suite.cases():
                fn, args, grid, opts, reset, validate = suite.prepare(case, POLICY["screen_seed"])
                with census.observe(case):
                    for _ in range(2):
                        reset()
                        fn[lambda meta: grid](*args, **opts)
                        validate()
                census.finish(events)
                row, = (r for r in census.launches.values() if r["case"] == case)
                plan = native.compile_drf_prefetch(fn, args, grid=grid, options=opts)
                expected = plan.report()
                info = census.binaries[row["binary"]]
                if row["calls"] != 2 or row["binary"] != plan.candidates["base"].hash:
                    raise ValueError(f"launch capture mismatch for {case}")
                if info["status"] not in ("has candidate", "no participation metadata"):
                    raise ValueError(f"unexpected census status for {case}: {info}")
                if info["facts"] != expected.pop("facts") or (info["facts"] and row["decision"] != expected):
                    raise ValueError(f"decision mismatch for {case}")
    print(f"Collector matched public selector on {len(census.launches)} cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-capture", action="store_true")
    parser.add_argument("--rescore", action="store_true", help="verify archived summary without launching kernels")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--stress", action="store_true", help="use only the separate constructed stress suite")
    suite.add_argument("--extended", action="store_true", help="use upstream sibling-loop and recurrence fixtures")
    args = parser.parse_args()
    suites = SUITES
    if args.stress:
        import corpus_stress
        suites = (corpus_stress,)
    elif args.extended:
        import corpus_layernorm
        import corpus_mamba
        import corpus_recurrence
        import corpus_rms_backward
        suites = (corpus_layernorm, corpus_rms_backward, corpus_recurrence, corpus_mamba)
    output = args.output
    if args.check_capture:
        return check_capture(suites)
    if not output:
        parser.error("--output required")
    if args.rescore:
        if rescore(output) != json.loads((output / "summary.json").read_text()):
            raise ValueError("summary does not match recorded measurements")
        print("Summary reproduced")
        return
    torch.set_num_threads(4)
    output.mkdir(parents=True)
    rows, recipes = freeze(output, suites)
    print(f"Frozen {len(rows)} cases")
    samples = {r["case"]: [] for r in rows}
    for seed in [POLICY["screen_seed"], *POLICY["confirmation_seeds"]]:
        pilot = seed == POLICY["screen_seed"]
        order = rows.copy()
        random.Random(seed).shuffle(order)
        for row in order:
            case = row["case"]
            print(seed, case, flush=True)
            trial = measure(row, recipes[case], seed, POLICY["screen_rounds" if pilot else "confirmation_rounds"])
            samples[case].append(trial)
        if pilot:
            # Record both pilot choices before generating any confirmation inputs.
            decisions = {}
            for r in rows:
                times = samples[r["case"]][0].get("samples_us", {})
                decisions[r["case"]] = dict(screened=screen(times, r["decision"]["shortlist"]),
                                             full_screen=screen(times, list(r["binaries"])))
            save(output / "screens.json", decisions)
    save(output / "samples.json.gz", samples)
    summary = rescore(output)
    save(output / "summary.json", summary)
    print(json.dumps(summary["groups"]["all"], indent=2))


if __name__ == "__main__":
    main()
