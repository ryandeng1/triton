"""Identify the next independence check after a rejected llvm.intr.assume.

Diagnostic inputs stop at latency assignment. They never reach a backend code
generator, JIT cache, runtime or GPU.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from optimization_census import ENV, capture_stderr, configure_replay, digest, locate, read, save


def probe(job):
    from triton._C.libtriton import ir, passes
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend

    row, path = job
    configure_replay(row)
    target = GPUTarget(**row["target"])
    backend = CUDABackend(target)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    add_latencies = passes.ttgpuir.add_assign_latencies
    observations = {}

    class Finished(Exception):
        pass

    def stop(pm, *args):
        pm.run(mod, "before_latencies")
        original = str(mod).splitlines()
        # LLVM assume has no results. Drop only entire lines with this
        # operation in a temporary copy *after* the loop transforms.
        filtered = [line for line in original if not line.lstrip().startswith("llvm.intr.assume ")]
        if len(filtered) == len(original):
            raise ValueError(f"no standalone llvm.intr.assume in {path}")
        observations["omitted"] = len(original) - len(filtered)
        for label, lines in [("control", original), ("probe", filtered)]:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".ttgir") as tmp:
                tmp.write("\n".join(lines) + "\n")
                tmp.flush()
                test = ir.parse_mlir_module(tmp.name, ctx)
                test.context = ctx
            manager = ir.pass_manager(ctx)
            add_latencies(manager, *args)
            with capture_stderr() as log:
                manager.run(test, "latencies_only")
                log.seek(0)
                events = [line.split(" ", 5)[1:] for line in log.read().decode().splitlines()
                          if line.startswith(("TRITON_OPT global_independence ", "TRITON_OPT global_effect "))]
            observations[label] = events
        raise Finished

    with patch.object(passes.ttgpuir, "add_assign_latencies", stop):
        try:
            backend.make_ttgir(mod, {}, backend.parse_options(row["options"]), target.arch)
        except Finished:
            if not any(e[3] == "llvm.intr.assume" for e in observations["control"]):
                raise ValueError(f"could not reproduce the original rejection in {path}")
            return row["key"], observations
    raise ValueError("missing latency assignment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ[ENV] = "1"
    jobs = []
    for row in read(args.census / "decisions.json.gz"):
        if not any(e[0] == "global_effect" and e[3] == "llvm.intr.assume" for e in row["events"]):
            continue
        path, _ = locate(args.cache, row["key"])
        if digest(path.read_bytes()) != row["ttir"]:
            raise ValueError(f"cached TTIR changed for {path}")
        jobs.append((row, path))
    print(f"Probing {len(jobs)} inputs", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = dict(pool.map(probe, jobs))
    save(args.census / "probe.json.gz", results)
    print(Counter(tuple(e[2] for e in r["probe"] if e[:2] == ["global_independence", "rejected"])
                  for r in results.values()))


if __name__ == "__main__":
    main()
