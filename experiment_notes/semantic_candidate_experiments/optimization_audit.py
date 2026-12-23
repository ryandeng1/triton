"""Check replay fidelity and inspect reduction barriers in existing cubins."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import subprocess

from optimization_census import ENV, configure_replay, digest, locate, read, save


def inspect(job):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend

    row, path, shared, war = job
    configure_replay(row)
    target = GPUTarget(**row["target"])
    backend = CUDABackend(target)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    original = ir.parse_mlir_module(str(path.with_suffix(".ttgir")), ctx)
    original.context = ctx
    if digest(str(original).encode()) != row["cached_ttgir"]:
        raise ValueError(f"cached TTGIR changed for {path}")
    key = row["key"]
    check = None
    if row["ttgir"] != row["cached_ttgir"]:
        replay = ir.parse_mlir_module(str(path), ctx)
        replay.context = ctx
        backend.make_ttgir(replay, {}, backend.parse_options(dict(row["options"])), target.arch)
        check = dict(key=key, repeat_matches=digest(str(replay).encode()) == row["ttgir"],
                     cache_no_debug=digest(original.str_nodebug().encode()),
                     replay_no_debug=digest(replay.str_nodebug().encode()))

    candidate = None
    if war:
        # Count reductions in each region separately. A single static
        # reduction can itself cause a WAR across the loop backedge.
        counts = Counter()

        def visit(op):
            if op.get_name() == "tt.reduce":
                counts[op.get_block().get_parent().id()] += 1

        original.walk(visit)
        cubin = path.with_suffix(".cubin")
        sass = subprocess.check_output(["nvdisasm", "-g", str(cubin)], text=True)
        candidate = dict(key=key, site=row["site"], shared_bytes=shared, war_before_reduce=war,
                         reductions=sum(counts.values()), max_in_one_region=max(counts.values(), default=0),
                         cubin=digest(cubin.read_bytes()), bar_sync=sass.count("BAR.SYNC"))
    return check, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.environ[ENV] = "0"
    jobs = []
    for row in read(args.census / "decisions.json.gz"):
        war = sum(n for stage, _, reason, op, _, n in row["events"]
                  if (stage, reason, op) == ("membar", "cta_war", "tt.reduce")
                  and row["suite"] != "language_tests")
        if not war and row["ttgir"] == row["cached_ttgir"]:
            continue
        path, meta = locate(args.cache, row["key"])
        if digest(path.read_bytes()) != row["ttir"]:
            raise ValueError(f"cached TTIR changed for {path}")
        jobs.append((row, path, meta["shared"], war))
    print(f"Inspecting {len(jobs)} inputs", flush=True)
    checks, candidates = [], []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for check, candidate in pool.map(inspect, jobs):
            if check:
                checks.append(check)
            if candidate:
                candidates.append(candidate)
    save(args.census / "audit.json", dict(cache_comparisons=checks, reduction_examples=candidates))
    print(f"{len(candidates)} operator and benchmark inputs with WAR before a reduction")
    print(f'{sum(c["cache_no_debug"] != c["replay_no_debug"] for c in checks)} TTGIR differences without debug info')
    if any(not c["repeat_matches"] for c in checks):
        raise ValueError("repeat differed from an earlier replay, inspect audit.json")


if __name__ == "__main__":
    main()
