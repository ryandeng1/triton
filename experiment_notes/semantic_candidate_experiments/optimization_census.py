"""Replay CUDA TTIR through the real optimization and synchronization passes.

Reads compiler caches only. No Python kernel sources, generated code or GPU launches
are replayed. Each worker uses the same process-wide diagnostic setting throughout.
"""
import argparse
from base64 import b32encode
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "results/corpus_final"
ENV = "TRITON_OPTIMIZATION_DIAGNOSTICS"
# This CUDA pass option is recorded in cache metadata, outside CUDAOptions.
# Only restore known compiler settings, never arbitrary environment keys.
LHS_TMEM = "ALLOW_LHS_TMEM_LAYOUT_CONVERSION"


def configure_replay(row):
    os.environ[LHS_TMEM] = row.get("environment", {}).get(LHS_TMEM, "false")


def digest(data):
    return sha256(data).hexdigest()


def save(path, obj):
    if path.suffix == ".gz":
        with gzip.open(path, "xt") as stream:
            json.dump(obj, stream, separators=(",", ":"), sort_keys=True)
    else:
        with path.open("x") as stream:
            json.dump(obj, stream, indent=2, sort_keys=True)
            stream.write("\n")


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def locate(roots, key):
    folder = b32encode(bytes.fromhex(key)).decode().rstrip("=")
    for root in roots:
        files = list((root / folder).glob("*.ttir"))
        if files:
            path, = files
            meta = json.loads(path.with_suffix(".json").read_bytes())
            if meta["hash"] != key:
                raise ValueError(f"input cache key mismatch for {path}")
            return path, meta
    raise FileNotFoundError(f"no compiled TTIR for {key}")


def inputs(args):
    # Give priority to the existing operator/test census over new parameter
    # sweeps. In particular, a warmup of the same case adds no extra evidence.
    for suite, cache in [("operators", args.operators), ("tests", args.tests)]:
        if not cache:
            continue
        prior = read(args.archive / suite / "diagnostics.json.gz")["records"]
        binaries = read(args.archive / suite / "capture.json.gz")["binaries"]
        for key, entry in sorted(prior.items()):
            path, meta = locate([cache, Path.home() / ".triton/cache"], key)
            if entry["ttir"] != digest(path.read_bytes()) or meta["name"] != entry["name"]:
                raise ValueError(f"archived TTIR mismatch for {key}")
            yield suite, path, meta, binaries[key]["options"], binaries[key]["module"]

    if args.warm_trace:
        records = {}
        for file in sorted(args.warm_trace.glob("*.jsonl")):
            for line in file.read_text().splitlines():
                row = json.loads(line)
                records.setdefault(row["hash"], row)
        if not records:
            raise ValueError("no compiler traces")
        for key, row in sorted(records.items()):
            path, meta = locate([args.warm_cache], key)
            suite = "kernel_tests" if row["test"].startswith("python/triton_kernels/") else "language_tests"
            # Metadata may have been overwritten by total warp count after
            # specialization. Use the original module's warps per CTA.
            match = re.search(r'"ttg.num-warps" = (\d+)', path.with_suffix(".ttgir").read_text())
            if not match:
                raise ValueError(f"no num-warps in {key}")
            yield suite, path, meta, dict(meta, num_warps=int(match[1])), row["test"].split("[")[0]


def index(args):
    from triton.backends.nvidia.compiler import CUDAOptions

    seen = {}
    counts = Counter()
    for suite, path, meta, opts, origin in inputs(args):
        counts[suite] += 1
        data = path.read_bytes()
        ttir = digest(data)
        # Include all input options except toolchain library paths. None of
        # the passes being surveyed link external bitcode.
        opts = {k: v for k, v in opts.items() if k in CUDAOptions.__dataclass_fields__ and k != "extern_libs"}
        if opts.get("ir_override") or meta["target"]["backend"] != "cuda":
            raise ValueError(f"unsupported replay input {path}")
        environment = {LHS_TMEM: meta[LHS_TMEM]} if LHS_TMEM in meta else {}
        identity = [ttir, meta["target"], opts]
        if environment:
            identity.append(environment)
        ident = digest(json.dumps(identity, sort_keys=True).encode())
        if ident in seen:
            continue
        loc = re.search(rb'loc\("([^"\n]+\.py)":(\d+):\d+\)', data)
        source = f"{Path(loc[1].decode()).name}:{int(loc[2])}" if loc else "unknown"
        seen[ident] = dict(key=meta["hash"], path=str(path), suite=suite, origin=origin, input=ident,
                           ttir=ttir, target=meta["target"], options=opts, site=f"{source}/{path.stem}")
        if environment:
            seen[ident]["environment"] = environment
    return list(seen.values()), counts


@contextmanager
def capture_stderr():
    # Native diagnostics bypass Python's sys.stderr. Each process handles
    # exactly one module at a time, including threaded passes in that module.
    with tempfile.TemporaryFile() as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield log
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def compile_one(row):
    configure_replay(row)
    from triton._C.libtriton import ir, nvidia
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend

    target = GPUTarget(**row["target"])
    backend = CUDABackend(target)
    options = backend.parse_options(dict(row["options"]))
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    mod = ir.parse_mlir_module(row["path"], ctx)
    mod.context = ctx
    meta = {}
    backend.make_ttgir(mod, meta, options, target.arch)
    ttgir = digest(str(mod).encode())
    # Reparse the cache as well so both sides use the same MLIR printer.
    # This is a separate comparison from the paired diagnostics-off replay.
    if os.environ[ENV] == "1":
        original = ir.parse_mlir_module(str(Path(row["path"]).with_suffix(".ttgir")), ctx)
        original.context = ctx
        cached = digest(str(original).encode())
    else:
        cached = row["cached_ttgir"]

    class ReachedMembar(Exception):
        pass

    add_membar = nvidia.passes.ttgpuir.add_membar

    def stop(pm, *args):
        add_membar(pm, *args)
        pm.run(mod, "through_membar")
        raise ReachedMembar

    with patch.object(nvidia.passes.ttgpuir, "add_membar", stop):
        try:
            backend.make_llir(mod, meta, options, target.arch)
        except ReachedMembar:
            return dict(ttgir=ttgir, cached_ttgir=cached, after_membar=digest(str(mod).encode()))
        raise ValueError("CUDA pipeline did not run membar")


def process(row):
    with capture_stderr() as log:
        try:
            hashes = compile_one(row)
        except Exception as exc:
            log.seek(0)
            return dict(error=str(exc)[:320], detail=log.read().decode(errors="replace")[-500:])
        log.seek(0)
        messages = log.read().decode(errors="replace").splitlines()
    events = Counter()
    for line in messages:
        if line.startswith("TRITON_OPT "):
            _, stage, outcome, reason, op, location = line.split(" ", 5)
            if outcome not in ("accepted", "rejected", "skipped", "inserted"):
                raise ValueError(line)
            events[(stage, outcome, reason, op, location)] += 1
    return dict(**hashes, events=[[*key, n] for key, n in sorted(events.items())])


def replay(rows, workers, trace):
    # Set the environment before spawning, including before the first import
    # of Triton in a child. Never reuse an enabled worker for the control.
    os.environ[ENV] = "1" if trace else "0"
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(process, rows, chunksize=3), 1):
            if i % 250 == 0:
                print(f"trace={trace}: {i}/{len(rows)}", flush=True)
            yield result


def aggregate(rows):
    events = Counter()
    affected = Counter()
    distinct = defaultdict(Counter)
    sites, exceptional = Counter(), Counter()
    for r in rows:
        if "error" in r:
            exceptional["errors"] += 1
            continue
        sites[r["site"]] += 1
        observed = set()
        for stage, outcome, reason, op, loc, n in r["events"]:
            # Never sum these rows across different gates. One loop can
            # encounter several gates and be transformed in a later pass.
            keys = [stage, f"{stage} {outcome}", f"{stage} {outcome} {reason}"]
            if stage in ("membar", "global_effect"):
                keys.append(f"{stage} {outcome} {reason} {op}")
            for k in keys:
                events[k] += n
                observed.add(k)
        for k in observed:
            distinct[k][r["site"]] += 1
        affected.update(observed)
        exceptional["with_events"] += bool(observed)
    return dict(inputs=len(rows), sites=len(sites), **exceptional, counts={
        key: dict(sites=len(distinct[key]), inputs=affected[key], events=n,
                  mean_site_fraction=round(sum(hits / sites[site] for site, hits in distinct[key].items())
                                           / len(sites), 6)) for key, n in events.items()
    })


def summarize(rows):
    groups = {"all": rows, "archive": [r for r in rows if r["suite"] in ("operators", "tests")],
              "non_language": [r for r in rows if r["suite"] != "language_tests"]}
    for name in sorted({r["suite"] for r in rows}):
        groups[name] = [r for r in rows if r["suite"] == name]
    return {k: aggregate(v) for k, v in groups.items() if v}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("operators", "tests", "warm-cache", "warm-trace"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--archive", type=Path, default=ARCHIVE,
                        help="capture and diagnostic manifests for the two archived suites")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--verify", action="store_true", help="repeat with diagnostics disabled and compare both IRs")
    parser.add_argument("--rescore", action="store_true", help="verify archived totals without the compiler caches")
    args = parser.parse_args()
    output = args.output
    if args.rescore:
        rows = read(output / "decisions.json.gz")
        if summarize(rows) != json.loads((output / "summary.json").read_text()):
            raise ValueError("summary mismatch")
        print("Summary reproduced")
        return
    if bool(args.warm_trace) != bool(args.warm_cache):
        parser.error("specify both --warm-cache and --warm-trace")
    rows, counts = index(args)
    rows = rows[:args.limit]
    if not rows:
        parser.error("no inputs")
    from triton._C import libtriton
    output.mkdir(parents=True)
    save(output / "environment.json", dict(compiler=digest(Path(libtriton.__file__).read_bytes()),
                                           checkout=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                                            cwd=HERE, text=True).strip(),
                                           scripts={f.name: digest(f.read_bytes()) for f in
                                                    (Path(__file__), HERE / "optimization_sample.py")},
                                           collected=counts, unique=len(rows), verify=args.verify))
    print(f"Replaying {len(rows)} unique specializations from {counts}", flush=True)
    for row, result in zip(rows, replay(rows, args.workers, True), strict=True):
        row.update(result)
    save(output / "decisions.json.gz", [{k: v for k, v in row.items() if k != "path"} for row in rows])
    save(output / "summary.json", summarize(rows))
    failed = sum("error" in r for r in rows)
    if failed or not any(r.get("events") for r in rows):
        raise ValueError(f"{failed} compilation errors or no diagnostics, inspect decisions.json.gz")
    if args.verify:
        mismatches = []
        for row, control in zip(rows, replay(rows, args.workers, False), strict=True):
            if control.get("events") != [] or any(row[k] != control.get(k) for k in ("ttgir", "after_membar")):
                mismatches.append(dict(key=row["key"], control=control))
        cache_differences = [r["key"] for r in rows if r["ttgir"] != r["cached_ttgir"]]
        save(output / "verification.json", dict(compared=len(rows), mismatches=mismatches,
                                                cache_differences=cache_differences))
        print(f"{len(cache_differences)} TTGIR differences from the original caches")
        if mismatches:
            raise ValueError(f"{len(mismatches)} differences, inspect verification.json")
        print("Control IR matched at both checkpoints")


if __name__ == "__main__":
    main()
