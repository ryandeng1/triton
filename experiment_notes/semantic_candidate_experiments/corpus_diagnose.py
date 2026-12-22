"""Diagnose coverage using cached TTIR, without launching or recompiling kernels.

Run the actual CUDA pipeline up to the prefetch pass and inspect its input.
Categories are necessary structural checks, not a reconstruction of the proof.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.runtime.cache import _base32
from corpus_capture import digest, save


def analyze(path, options, target):
    backend = CUDABackend(GPUTarget(**target))
    opts = backend.parse_options(dict(options, enable_drf_prefetch=True))
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    mod = ir.parse_mlir_module(str(path), context)
    mod.context = context

    class ReachedPrefetch(Exception):
        pass

    def stop(pm, *args):
        pm.run(mod, "before_prefetch")
        raise ReachedPrefetch

    with patch.object(passes.ttir, "add_prefetch_replicated", stop):
        try:
            backend.make_ttgir(mod, {}, opts, target["arch"])
        except ReachedPrefetch:
            pass
        else:
            raise ValueError("target pipeline did not include prefetch")

    loops = []
    counts = defaultdict(Counter)

    def visit(op):
        name = op.get_name()
        if name == "scf.for":
            accesses = counts[op.get_region(0).id()]
            loops.append(dict(results=op.get_num_results(), loads=accesses["tt.load"], stores=accesses["tt.store"]))
        elif name in ("tt.load", "tt.store"):
            region = op.get_block().get_parent()
            while region is not None:
                counts[region.id()][name] += 1
                region = region.get_parent_region()

    mod.walk(visit)  # Post-order. Include accesses nested within conditionals.
    if not loops:
        reason = "no scf.for"
    elif len(loops) > 1:
        reason = "multiple loops"
    elif loops[0]["results"]:
        reason = "loop-carried values"
    elif not loops[0]["stores"]:
        reason = "no ordinary store in loop"
    elif loops[0]["loads"] < 2:
        reason = "fewer than two ordinary loads"
    else:
        reason = "passes structural checks"

    pm = ir.pass_manager(context)
    passes.ttir.add_prefetch_replicated(pm, opts.drf_prefetch_max_regs, False)
    pm.run(mod, "check_prefetch")
    return dict(loops=loops, category=reason, selected_loads=mod.get_int_attr("ttg.drf_prefetch_loads"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="existing census directory")
    args = parser.parse_args()
    with gzip.open(args.output / "capture.json.gz") as f:
        capture = json.load(f)
    records = {}
    for key, info in capture["binaries"].items():
        if not info.get("probes"):
            continue
        # Some upstream tests reset TRITON_CACHE_DIR via fresh_knobs.
        for root in (args.cache, Path.home() / ".triton/cache"):
            ttir = next((root / _base32(key)).glob("*.ttir"), None)
            if ttir is not None:
                break
        if ttir is None:
            raise FileNotFoundError(f"no cached TTIR for {key}")
        meta = json.loads(ttir.with_suffix(".json").read_text())
        if meta["hash"] != key:
            raise ValueError(f"cached specialization mismatch for {key}")
        target = meta["target"]
        record = analyze(ttir, info["options"], target)
        if record["selected_loads"] != (info["probes"]["prefetch"].get("facts") or {}).get("loads"):
            raise ValueError(f"reconstructed proof mismatch for {key}")
        records[key] = dict(record, name=info["name"], ttir=digest(ttir))
    summary = Counter(r["category"] for r in records.values())
    save(args.output / "diagnostics.json.gz", dict(script=digest(__file__), counts=summary, records=records))
    print(summary)


if __name__ == "__main__":
    main()
