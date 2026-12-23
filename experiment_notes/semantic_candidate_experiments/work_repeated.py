"""Screen for repeated global load operands in saved LLVM, PTX and SASS."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

from optimization_census import HERE, digest, locate, read


def repeated_calls(llvm):
    # LLVM value names are scoped to one function. Match the entire RHS,
    # including all operands, attributes, and the exact debug metadata ID.
    calls = defaultdict(list)
    function = 0
    for line_no, line in enumerate(llvm.splitlines(), 1):
        if line.startswith("define "):
            function += 1
        if "ld.global." in line and " asm " in line and "!dbg !" in line:
            calls[(function, line.split(" = ", 1)[1])].append(line_no)
    return [lines for lines in calls.values() if len(lines) > 1]


def inspect_one(job):
    group, row, roots = job
    ttir, _ = locate(roots, row["key"])
    cubin = ttir.with_suffix(".cubin")
    if digest(ttir.read_bytes()) != row["ttir"] or digest(cubin.read_bytes()) != row["cubin"]:
        raise ValueError(ttir)
    llir = ttir.with_suffix(".llir").read_bytes()
    groups = repeated_calls(llir.decode())
    if not groups:
        return None
    ptx = ttir.with_suffix(".ptx").read_bytes()
    ptx_loads = len(re.findall(rb"\bld\.global\.", ptx))
    sass = subprocess.check_output(["nvdisasm", "-c", str(cubin)], text=True)
    # Count only LDG. In particular, exclude LDGSTS asynchronous copies.
    sass_loads = len(re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?LDG\b", sass))
    return dict(group=group, key=row["key"], site=row["site"], llir=digest(llir), ptx=digest(ptx),
                llvm_line_groups=groups, extra_calls=sum(len(v) - 1 for v in groups),
                ptx_loads=ptx_loads, sass_loads=sass_loads)


def score(groups, candidates):
    by_key = {(c["group"], c["key"]): c for c in candidates}
    if len(by_key) != len(candidates):
        raise ValueError("duplicate candidates")
    summary = {}
    seen = 0
    for group, rows in groups.items():
        hits = [by_key[group, row["key"]] for row in rows if (group, row["key"]) in by_key]
        seen += len(hits)
        equal = [r for r in hits if r["ptx_loads"] == r["sass_loads"] > 0]
        adjacent = [r for r in hits if any(b == a + 1 for group_lines in r["llvm_line_groups"]
                                           for a, b in zip(group_lines, group_lines[1:]))]
        summary[group] = dict(adjacent_variants=len(adjacent), adjacent_sites=len({r["site"] for r in adjacent}),
                              adjacent_equal=[r["key"] for r in adjacent if r in equal],
                              variants=len(rows), sites=len({r["site"] for r in rows}),
                              repeated_variants=len(hits), repeated_sites=len({r["site"] for r in hits}),
                              sass_fewer=sum(r["sass_loads"] < r["ptx_loads"] for r in hits),
                              sass_more=sum(r["sass_loads"] > r["ptx_loads"] for r in hits),
                              equal_variants=len(equal), equal_sites=dict(Counter(r["site"] for r in equal)))
    if seen != len(candidates):
        raise ValueError("unrecognized candidates")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, default=HERE / "results/work_screen_final")
    p.add_argument("--output", type=Path, default=HERE / "results/work_inductor_final/repeated.json")
    p.add_argument("--cache", type=Path, nargs="+", help="Rebuild from caches instead of rescoring")
    args = p.parse_args()
    groups = {g: read(args.screen / f"{g}.json.gz") for g in ("original", "inductor", "external")}
    if args.cache:
        jobs = [(g, r, args.cache) for g, rows in groups.items() for r in rows]
        with ThreadPoolExecutor(max_workers=6) as workers:
            candidates = [r for r in workers.map(inspect_one, jobs) if r is not None]
        report = dict(summary=score(groups, candidates), candidates=candidates)
        with args.output.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    else:
        report = json.loads(args.output.read_text())
        if score(groups, report["candidates"]) != report["summary"]:
            raise ValueError("summary mismatch")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
