"""Measure TTIR coverage in the original TritonBench and triton_kernels census.

Requires the original compiler cache directories. Only reads the cached TTIR
and metadata, with no grid specialization, alias annotations or GPU launches.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import re
import subprocess

from optimization_census import digest, locate, read, save

INDEX = Path(__file__).resolve().parent / "results/optimization_census_final/decisions.json.gz"
SUITES = {"operators": "TritonBench", "tests": "triton_kernels", "kernel_tests": "triton_kernels"}
FLAG = "--triton-forward-private-tiles"


def screen(row, *, opt, cache):
    path, meta = locate(cache, row["key"])
    data = path.read_bytes()
    if (digest(data) != row["ttir"] or meta["target"] != row["target"]
            or path.stem != row["site"].rsplit("/", 1)[-1] or meta["num_ctas"] != row["options"]["num_ctas"]):
        raise ValueError(f"Cache entry differs from the census at {path}")
    if meta["num_ctas"] != 1 or meta["target"]["backend"] != "cuda" or b"tt.experimental_" in data:
        raise ValueError(f"Expected one-CTA CUDA TTIR without argument contracts at {path}")

    # Print both sides with the same optimizer to exclude parser/printer changes.
    def run(*flags):
        return subprocess.check_output([opt, "--mlir-disable-threading", *flags], input=data, timeout=30)

    before, after = run(), run(FLAG)
    counts = {f"{op}s_{stage}": len(re.findall(rb"\btt\." + op.encode() + rb"\b", text))
              for stage, text in (("before", before), ("after", after)) for op in ("load", "store")}
    return dict(counts, changed=before != after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, required=True, help="Path to triton-opt")
    parser.add_argument("--cache", type=Path, nargs="+", required=True, help="Original Triton cache roots")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}")
    rows = [r for r in read(INDEX) if r["suite"] in SUITES]
    suites = Counter(r["suite"] for r in rows)
    if suites != {"operators": 60, "tests": 153, "kernel_tests": 969}:
        raise ValueError(f"Unexpected census inputs {suites}")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(screen, opt=args.opt.resolve(), cache=args.cache), rows))
    summary, hits = {}, []
    for family in sorted(set(SUITES.values())):
        sites, counts = set(), Counter()
        for row, result in zip(rows, results, strict=True):
            if SUITES[row["suite"]] != family:
                continue
            sites.add(row["site"])
            counts.update(result)
            counts["inputs"] += 1
            if result["changed"]:
                hits.append(dict(site=row["site"], suite=row["suite"], key=row["key"], **result))
        summary[family] = dict(counts, sites=len(sites))
    save(args.output, dict(optimizer_sha256=digest(args.opt.read_bytes()), manifest_sha256=digest(INDEX.read_bytes()),
                           args=[FLAG], suites=suites, summary=summary, hits=hits))
    print(summary)


if __name__ == "__main__":
    main()
