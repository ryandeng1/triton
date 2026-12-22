"""Diagnose coverage using cached TTIR, without launching or recompiling kernels.

Run the actual CUDA pipeline up to the prefetch pass and inspect its input.
The original categories describe loop structure. Use --compare-output to
recheck an archived census with a new pass, preserving the original results.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from triton._C import libtriton
from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import CUDABackend
from triton.experimental.semantic_contracts import prefetch
from triton.runtime.cache import _base32
from corpus_capture import digest, save


def analyze(path, options, target, *, compare=False):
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

    if compare:
        before = str(mod)
    pm = ir.pass_manager(context)
    passes.ttir.add_prefetch_replicated(pm, opts.drf_prefetch_max_regs, False)
    pm.run(mod, "check_prefetch")
    result = dict(loops=loops, category=reason, selected_loads=mod.get_int_attr("ttg.drf_prefetch_loads"))
    if compare:
        # The duplicated layout adds one scf.for per guarded transformation.
        # Multiple candidates may change the IR without publishing metadata.
        after_loops = []
        mod.walk(lambda op: after_loops.append(op) if op.get_name() == "scf.for" else None)
        fields = ("axis", "program_axis", "begin", "end", "trips", "loads", "upper_arg", "step")
        facts = {key: value for key in fields if (value := mod.get_int_attr("ttg.drf_prefetch_" + key)) is not None}
        result.update(ir_changed=before != str(mod), added_loops=len(after_loops) - len(loops), facts=facts or None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="existing census directory")
    parser.add_argument("--compare-output", type=Path, help="write a separate comparison against archived diagnostics")
    args = parser.parse_args()
    capture_path = args.output / "capture.json.gz"
    diagnostics = args.output / "diagnostics.json.gz"
    with gzip.open(capture_path) as f:
        capture = json.load(f)
    if args.compare_output:
        with gzip.open(diagnostics) as f:
            previous = json.load(f)
        if previous["records"].keys() != {k for k, b in capture["binaries"].items() if b.get("probes")}:
            raise ValueError("captured specialization set differs from archived diagnostics")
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
        old_probe = info["probes"]["prefetch"]
        old_loads = (old_probe.get("facts") or {}).get("loads")
        ttir_hash = digest(ttir)
        if args.compare_output:
            prior = previous["records"][key]
            if prior["ttir"] != ttir_hash or prior["name"] != info["name"] or prior["selected_loads"] != old_loads:
                raise ValueError(f"archived input or probe mismatch for {key}")
        record = analyze(ttir, info["options"], meta["target"], compare=bool(args.compare_output))
        if args.compare_output:
            if any(record[k] != prior[k] for k in ("loops", "category")):
                raise ValueError(f"pre-pass loop structure changed for {key}")
            record.update(previous_selected_loads=old_loads, previous_cubin_changed=old_probe.get("changed"))
            if record["facts"]:
                signature = dict(enumerate(info["signature"]))
                record["launches"] = [
                    dict(case=r["case"], grid=r["grid"], trips=prefetch._trip_count(record["facts"], signature, r["args"]))
                    for r in capture["launches"] if r["binary"] == key
                ]
        elif record["selected_loads"] != old_loads:
            raise ValueError(f"reconstructed proof mismatch for {key}")
        records[key] = dict(record, name=info["name"], ttir=ttir_hash)
    summary = Counter(r["category"] for r in records.values())
    data = dict(script=digest(__file__), counts=summary, records=records)
    if args.compare_output:
        rows = list(records.values())
        data["comparison"] = dict(
            capture=digest(capture_path), diagnostics=digest(diagnostics),
            previous_compiler=capture["environment"]["compiler"], compiler=digest(libtriton.__file__),
            verified_inputs=len(rows), previous_metadata=sum(r["previous_selected_loads"] is not None for r in rows),
            current_metadata=sum(r["selected_loads"] is not None for r in rows),
            changed=sum(r["ir_changed"] for r in rows),
            changed_without_metadata=sum(r["ir_changed"] and r["facts"] is None for r in rows),
            added_loops=sum(r["added_loops"] for r in rows))
        print(data["comparison"])
        args.compare_output.parent.mkdir(parents=True, exist_ok=True)
    save(args.compare_output or diagnostics, data)
    print(summary)


if __name__ == "__main__":
    main()
