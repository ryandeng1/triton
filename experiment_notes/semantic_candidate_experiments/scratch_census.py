"""Pair the same CUDA TTGIR with baseline placement and fixed-peak renaming."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

from optimization_census import HERE, ENV, capture_stderr, configure_replay, digest, locate, read, save

SWITCH = "TRITON_RENAME_SCRATCH"
DEFAULT = HERE / "results/optimization_census_final/decisions.json.gz"


def lower(row, path, enabled, codegen=False):
    from triton._C.libtriton import ir, nvidia
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend

    os.environ[SWITCH] = str(int(enabled))
    target = GPUTarget(**row["target"])
    backend = CUDABackend(target)
    # JSON encoded the hashable tuple-valued CUDA options as arrays.
    opts = backend.parse_options({k: tuple(v) if isinstance(v, list) else v
                                  for k, v in row["options"].items()})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    meta = {}
    if codegen:
        llir = backend.make_llir(mod, meta, opts, target.arch)
        ptx = backend.make_ptx(llir, meta, opts, target.arch)
        cubin = backend.make_cubin(ptx, meta, opts, target.arch)
        with tempfile.NamedTemporaryFile(suffix=".cubin") as tmp:
            tmp.write(cubin)
            tmp.flush()
            sass = subprocess.check_output(["nvdisasm", tmp.name], text=True)
        return dict(cubin=digest(cubin), bar_sync=sass.count("BAR.SYNC"), shared=meta["shared"])

    if digest(str(mod).encode()) != row["cached_ttgir"]:
        raise ValueError(f"TTGIR changed for {path}")

    class Done(Exception):
        pass

    add_membar = nvidia.passes.ttgpuir.add_membar

    def stop(pm, *args):
        add_membar(pm, *args)
        pm.run(mod, "through_membar")
        raise Done

    with patch.object(nvidia.passes.ttgpuir, "add_membar", stop):
        try:
            backend.make_llir(mod, meta, opts, target.arch)
        except Done:
            return dict(ir=digest(mod.str_nodebug().encode()), shared=mod.get_int_attr("ttg.shared"))
    raise ValueError("missing Membar")


def process(job):
    row, path, shared = job
    configure_replay(row)
    results = []
    for enabled in [False, True]:
        with capture_stderr() as log:
            result = lower(row, path, enabled)
            log.seek(0)
            lines = log.read().decode().splitlines()
        events = Counter()
        for line in lines:
            if line.startswith(("TRITON_OPT membar ", "TRITON_OPT scratch_rename ")):
                _, stage, outcome, reason, op, loc = line.split(" ", 5)
                events[(stage, outcome, reason, op, loc)] += 1
        result["events"] = [[*e, n] for e, n in sorted(events.items())]
        result["barriers"] = sum(n for e, n in events.items() if e[0] == "membar")
        if result["shared"] != shared:
            raise ValueError(f"shared memory changed in {path}")
        results.append(result)
    base, renamed = results
    moves = sum(e[-1] for e in renamed["events"] if e[:2] == ["scratch_rename", "accepted"])
    if (base["ir"] != renamed["ir"]) != bool(moves):
        raise ValueError(f"unexpected IR change in {path}")
    if moves:
        for enabled, result in enumerate(results):
            with capture_stderr():
                result.update(lower(row, path, enabled, codegen=True))
            if result["shared"] != shared:
                raise ValueError(f"final shared memory changed in {path}")
    return dict(key=row["key"], site=row["site"], suite=row["suite"], moves=moves, base=base, renamed=renamed)


def summarize(rows):
    def counts(rs):
        changed = [r for r in rs if r["moves"]]
        total = dict(inputs=len(rs), sites=len({r["site"] for r in rs}), moved_inputs=len(changed),
                     moved_sites=len({r["site"] for r in changed}), moves=sum(r["moves"] for r in changed),
                     no_room=sum(any(e[2] == "no_aligned_space" for e in r["renamed"]["events"]) for r in rs))
        for field in ("barriers", "bar_sync"):
            delta = [r["base"][field] - r["renamed"][field] for r in changed]
            total[field] = dict(fewer=sum(d > 0 for d in delta), more=sum(d < 0 for d in delta),
                                unchanged=delta.count(0), saved=sum(delta),
                                baseline=sum(r["base"][field] for r in changed),
                                sites_improved=len({r["site"] for r, d in zip(changed, delta) if d > 0}))
        return total

    groups = {"all": rows, "non_language": [r for r in rows if r["suite"] != "language_tests"]}
    for suite in sorted({r["suite"] for r in rows}):
        groups[suite] = [r for r in rows if r["suite"] == suite]
    return {k: counts(rs) for k, rs in groups.items() if rs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--census", type=Path, default=DEFAULT)
    parser.add_argument("--cache", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--prefix", help="choose a kernel hash prefix for a smoke test")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    out = args.output
    if args.rescore:
        score = summarize(read(out / "pairs.json.gz"))
        if json.loads((out / "summary.json").read_text()) != score:
            raise ValueError("summary mismatch")
        print(score["all"])
        return
    if not args.cache:
        parser.error("supply compiler cache roots")
    os.environ[ENV] = "1"
    jobs = []
    for row in read(args.census):
        if args.prefix and not row["key"].startswith(args.prefix):
            continue
        path, meta = locate(args.cache, row["key"])
        jobs.append((row, path.with_suffix(".ttgir"), meta["shared"]))
    if not jobs:
        parser.error("no inputs")
    jobs.sort(key=lambda j: j[0]["suite"] == "language_tests")
    out.mkdir(parents=True)
    from triton._C import libtriton
    save(out / "environment.json", dict(compiler=digest(Path(libtriton.__file__).read_bytes()),
                                        census=digest(args.census.read_bytes()), script=digest(Path(__file__).read_bytes())))
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(process, jobs, chunksize=2), 1):
            results.append(result)
            if i % 250 == 0 or result["moves"]:
                print(i, result["site"], result["moves"], result["base"].get("bar_sync"),
                      result["renamed"].get("bar_sync"), flush=True)
    save(out / "pairs.json.gz", results)
    score = summarize(results)
    save(out / "summary.json", score)
    print(score["all"])


if __name__ == "__main__":
    main()
