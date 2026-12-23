"""Validate the archived screen and rebuild the site table and summary offline."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from statistics import median

from optimization_census import HERE, read
from work_screen import score

ROOT = HERE / "results"
OUT = ROOT / "work_screen_final"
SEEDS = {11, 22, 33}


def load(name):
    return json.loads((ROOT / name).read_text())


def indexed(group):
    rows = read(OUT / f"{group}.json.gz")
    by_key = {r["key"]: r for r in rows}
    assert len(rows) == len(by_key) and all(r["target"] == 100 for r in rows)
    if group != "original":
        provider = "inductor" if group == "inductor" else "external"
        name = "alignment" if group == "aligned" else "index"
        index = load(f"work_{provider}_final/{name}.json")
        assert by_key.keys() == index.keys()
        for key, row in by_key.items():
            entry = index[key]
            assert entry["site"] == row["site"]
            for field in ("ttir", "cubin"):
                ref = entry[field] if provider == "inductor" else entry["sha256"]["." + field]
                assert row[field] == ref
    return by_key


def compare(pairs):
    less = Counter()
    changes = defaultdict(list)
    for base, alt in pairs:
        a, b = base["stats"], alt["stats"]
        less.update(k for k in a if a[k] > b.get(k, 0))
        less["identical_code"] += base["code"] == alt["code"]
        less["larger"] += a["total"] < b["total"]
        less["down_10pct"] += 10 * b["total"] <= 9 * a["total"]
        changes[base["site"]].append((a["total"] - b["total"]) / a["total"])
    return dict(pairs=sum(map(len, changes.values())), sites=len(changes), counts=less,
                sites_down_10pct=sum(max(v) >= .1 for v in changes.values()),
                median_site_reduction=median(median(v) for v in changes.values()))


def controls(original, external):
    scalars = read(OUT / "scalars.json.gz")
    assert {r["key"] for r in scalars} == {k for k, r in original.items() if r["suite"] in ("tests", "operators")}
    pairs = []
    for row in scalars:
        if "skip" not in row:
            base = original[row["key"]]
            assert base["code"] == row["base"]["code"] and base["stats"] == row["base"]["stats"]
            pairs.append((base, row["fixed"]))
    aligned = indexed("aligned")
    index = load("work_external_final/alignment.json")
    assert {r["original_key"] for r in index.values()} == external.keys()
    alignment = compare((external[item["original_key"]], aligned[key]) for key, item in index.items())
    return dict(scalars=compare(pairs), skipped=Counter(r["skip"] for r in scalars if "skip" in r),
                alignment=alignment)


def timings(rows, rounds, ref):
    assert {r["seed"] for r in rows} == SEEDS and len(rows) == len(SEEDS)
    samples = defaultdict(list)
    paired = defaultdict(list)
    for r in rows:
        assert r["exact"]
        baseline = r["samples_us"][ref]
        for k, v in r["samples_us"].items():
            assert len(v) == rounds and min(v) > 0
            samples[k].append(median(v))
            paired[k].append(median(a / b for a, b in zip(baseline, v, strict=True)))
    return dict(us={k: median(v) for k, v in samples.items()},
                speedup={k: [min(v), median(v), max(v)] for k, v in paired.items()})


def live_cases(baselines):
    frozen = {seed: load(f"work_comparison_final/bench-{seed}.json")["results"] for seed in SEEDS}
    results = {}
    for name, ref in (("live", "base"), ("gemm", "pointer")):
        data = load(f"work_screen_final/{name}.json")
        assert not data["environment"]["allow_fp16_reduced_precision_reduction"]
        cases = defaultdict(list)
        for r in data["records"]:
            case = r["case"]
            entry = frozen[r["seed"]][case]
            assert entry["exact_all_outputs"]
            if name == "live":
                assert all(r["metadata"]["base"][k] == v for k, v in entry["triton"].items())
            else:
                for label in ("cta1", "cta2"):
                    assert r["metadata"][label]["scope"] == "tcgen05.mma.cta_group::" + label[-1]
            cases[case].append(r)
        results[name] = {k: timings(v, 60, ref) for k, v in cases.items()}
        if name == "live":
            for k, v in cases.items():
                results[name][k]["instructions"] = {t: v[0]["metadata"][t]["stats"]["total"] for t in ("base", "fixed")}
    results["broadcast"] = {}
    for k, data in load("work_screen_final/broadcast.json")["cases"].items():
        assert data["metadata"]["base"]["code"] == baselines[data["key"]]["code"]
        results["broadcast"][k] = timings(data["records"], 100, "base")
    data = load("work_screen_final/int4.json")
    assert data["metadata"]["base"]["code"] == baselines[data["key"]]["code"]
    grouped = defaultdict(list)
    for r in data["records"]:
        grouped[f'{r["k"]}x{r["n"]}'].append(r)
    results["int4"] = {k: timings(v, 60, "base") for k, v in grouped.items()}
    return results


def counters(name):
    # Sum every kernel in the range, then take the median across pairs.
    totals = defaultdict(Counter)
    with gzip.open(OUT / f"{name}.csv.gz", "rt") as f:
        rows = csv.DictReader(f)
        next(rows)  # Units
        for r in rows:
            label = r["Kernel Name"].split("/")[0].split("_")
            n, impl = label[2], label[-1]
            pair = label[3] if name == "match" else 0
            counts = totals[n, impl, pair]
            counts["launches"] += 1
            counts["warp_instructions"] += int(r["smsp__inst_executed.sum"])
            for end in ("hmma", "1cta", "2cta"):
                value, = [v for k, v in r.items() if k.startswith("sm__inst_executed_pipe_tensor")
                          and k.endswith("_" + end + ".sum")]
                counts[end] += int(value)
    grouped = defaultdict(list)
    for (n, impl, _), c in totals.items():
        grouped[f"mm_{n}_{impl}"].append(c)
    assert len(grouped) == (6 if name == "match" else 12)
    assert all(len(v) == (3 if name == "match" else 1) for v in grouped.values())
    return {k: {field: median(r[field] for r in v) for field in v[0]} for k, v in grouped.items()}


def main():
    data = {g: indexed(g) for g in ("original", "external", "inductor")}
    all_rows = {k: r for rows in data.values() for k, r in rows.items()}
    assert len(all_rows) == sum(map(len, data.values()))
    sites = score(list(all_rows.values()))
    summary = {}
    for name, rows in [*data.items(), ("combined", all_rows)]:
        table = score(list(rows.values()))
        metrics = [k for k in table[0] if k not in ("suite", "site", "variants")]
        summary[name] = dict(variants=len(rows), sites=len(table),
                             sites_with={k: sum(bool(t[k]) for t in table) for k in metrics},
                             variants_with={k: sum(t[k] for t in table) for k in metrics})
    summary.update(controls(data["original"], data["external"]))
    summary.update(live_cases(all_rows))
    summary["profiles"] = {n: counters(n) for n in ("match", "controls")}
    neighbors = read(OUT / "neighbors.json.gz")
    assert neighbors["checked"] == len(all_rows)
    hits = {c["key"] for c in neighbors["candidates"]}
    repeats = {r["key"] for r in load("work_inductor_final/repeated.json")["candidates"]}
    dots = neighbors["dots"]
    summary["dots"] = dict(variants=len(dots), sites=len({all_rows[k]["site"] for k in dots}),
                           candidates=[k for k, hits in dots.items() if hits])
    summary["nearby"] = dict(variants=len(hits), sites=len({all_rows[k]["site"] for k in hits}),
                             also_llvm=len(hits & repeats))
    with (OUT / "sites.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sites[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sites)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(len(all_rows), "specializations", len(sites), "sites")


if __name__ == "__main__":
    main()
