#!/usr/bin/env python3
"""Inventory loop memory accesses in archived TTGIR using only the standard library.

Run `python3 ownership_ir_survey.py --output /tmp/ownership-ir` from this directory.
This is a screen for manual review. An SSA address defined outside a loop
is stable even if its mask or control flow varies. Different roots may alias,
and a common root does not establish overlap. For carried pointers the root
is the initial argument only. Nested operations count toward enclosing loops.
Only tt.load, tt.store, and ttg.async_copy_global_to_local participate in
address comparisons. Atomics, barriers and TTNG operations are flagged.
Loop-internal pointer recomputations may be invariant even if unrecognized.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile


ROOT = Path(__file__).resolve().parents[1]
# Keep the source whitelist separate from deduplication. Everything else
# (including manual schedules, synthetic kernels and unit tests) is retained
# in the full inventory. Symbols alone cannot prove source provenance.
BASELINES = {
    "_ctc_loss_forward_kernel", "_embedding_dense_backward_count_kernel", "_embedding_dense_backward_kernel",
    "_embedding_dense_backward_kernel_scale_by_freq", "_layer_norm_bwd_dwdb", "_layer_norm_bwd_dx_fused",
    "_log_softmax_bwd_kernel", "_unfold_backward_kernel", "apply_rotary_pos_emb_kernel",
    "fused_sigmoid_gating_delta_rule_update_kernel", "liger_cross_entropy_backward_kernel",
    "rmsnorm_backward_original", "rmsnorm_forward_original", "scatter_add_2d_kernel", "upsample_bilinear2d_kernel",
}
SSA = r"%[\w.$-]+(?:#\d+)?"
LOOP = re.compile(r"\bscf\.(for|while)\b")
MEMORY = re.compile(r"\b(tt\.load|tt\.store|ttg\.async_copy_global_to_local|tt\.atomic_\w+)\s+[^%]*(" + SSA + ")")


def artifacts():
    for path in sorted(ROOT.rglob("*")):
        key = path.relative_to(ROOT).as_posix()
        if key.endswith(".ttgir"):
            yield key, path.read_text()
        elif key.endswith(".ttgir.gz"):
            with gzip.open(path, "rt") as f:
                yield key, f.read()
        elif key.endswith(".tar.xz"):
            with tarfile.open(path) as archive:
                for member in archive:
                    if member.isfile() and member.name.endswith(".ttgir"):
                        yield f"{key}!{member.name}", archive.extractfile(member).read().decode()


def fingerprint(text):
    # Each saved module contains one entry point. Keep SSA names, constants,
    # layout definitions and module attributes. Drop only locations and symbol.
    lines = [line for line in text.splitlines() if not line.startswith("#loc")]
    code = re.sub(r' loc\((?:"[^"]+"\()?#[\w.]+\)?\)', "", "\n".join(lines))
    code = re.sub(r"@[^ (]+\(", "@entry(", code, count=1)
    return hashlib.sha256(code.encode()).hexdigest()


def summarize(loop):
    accesses = loop["accesses"]
    loads = [a for a in accesses if a["op"] in ("load", "async_copy_global_to_local")]
    stores = [a for a in accesses if a["op"] == "store"]
    writes = {a["root"] for a in stores} - {"?"}
    shared = writes & {a["root"] for a in loads}
    fixed = {a["ptr"] for a in loads if a["stable"]} & {a["ptr"] for a in stores if a["stable"]}
    loop.update(
        stable_reads=sorted({a["root"] for a in loads if a["stable"]}),
        stable_writes=sorted({a["root"] for a in stores if a["stable"]}),
        stable_read_write_ssa=sorted(fixed),
        common_read_write_roots=sorted(shared),
        other_load_roots=sorted({a["root"] for a in loads} - writes - {"?"}),
        varying_read_with_stable_read_and_store=bool(stores and any(a["stable"] for a in loads)
                                                     and any(not a["stable"] for a in loads)),
        async_and_ordinary_loads={"async_copy_global_to_local", "load"} <= {a["op"] for a in loads},
    )


def inspect(text):
    """Track lexical SSA definitions and simple pointer provenance in the saved printer format."""
    loops, active = [], []
    defs = {}
    for i, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        while active and indent <= active[-1]["indent"] and not line.startswith("} do {"):
            active.pop()
        if "tt.func " in line:
            defs.update({name: (i, name) for name in re.findall(f"({SSA}): !tt.ptr", line)})
            continue
        if loop := LOOP.search(line):
            entry = dict(line=i, kind=loop[1], indent=indent, header=line.split(" -> ")[0], accesses=[], blockers=[])
            loops.append(entry)
            active.append(entry)
            if "iter_args(" in line:
                for arg, init in re.findall(f"({SSA}) = ({SSA})", line.split("iter_args(")[1]):
                    defs[arg] = (i, defs.get(init, (0, "?"))[1])
        if match := MEMORY.search(line):
            op, ptr = match.groups()
            origin, root = defs.get(ptr, (None, "?"))
            for entry in active:
                entry["accesses"].append(dict(line=i, op=op.split(".")[1], ptr=ptr, root=root,
                                              stable=origin is not None and origin < entry["line"],
                                              defined_at=origin, nested=indent > entry["indent"] + 2))
        if blocker := re.search(r"\b(tt\.atomic_\w+|ttg\.barrier|ttng\.\w+|tt\.call|volatile)\b", line):
            for entry in active:
                entry["blockers"].append([i, blocker[1]])
        if result := re.match(rf"({SSA})(?::[0-9]+)? = ([\w.]+) (.*)", line):
            dest, op, operands = result.groups()
            root = "?"
            if op in ("tt.addptr", "tt.splat", "tt.broadcast", "tt.expand_dims", "ttg.convert_layout", "tt.bitcast"):
                source = re.search(SSA, operands)
                if source:
                    root = defs.get(source[0], (0, "?"))[1]
            defs[dest] = (i, root)
    for entry in loops:
        summarize(entry)
    return loops


def statistics(records):
    loops = [loop for rec in records for loop in rec["loops"]]
    flags = ["stable_reads", "stable_writes", "stable_read_write_ssa", "common_read_write_roots",
             "varying_read_with_stable_read_and_store", "async_and_ordinary_loads", "blockers"]
    return dict(
        functions=len(records), functions_with_loops=sum(bool(r["loops"]) for r in records),
        symbols_with_loops=sorted({r["symbol"] for r in records if r["loops"]}), loops=len(loops),
        loops_matching={key: sum(bool(loop[key]) for loop in loops) for key in flags},
        stable_read_loops_by_symbol=dict(Counter(r["symbol"] for r in records for loop in r["loops"]
                                                if loop["stable_reads"])),
        mixed_root_loops_by_symbol=dict(Counter(r["symbol"] for r in records for loop in r["loops"]
                                               if loop["common_read_write_roots"] and loop["other_load_roots"])),
        partially_pipelined_by_symbol=dict(Counter(r["symbol"] for r in records for loop in r["loops"]
                                                  if loop["async_and_ordinary_loads"])),
        mixed_roots=sum(bool(loop["common_read_write_roots"] and loop["other_load_roots"]) for loop in loops),
        unknown_roots=sum(a["root"] == "?" for loop in loops for a in loop["accesses"]),
        unknown_definitions=sum(a["defined_at"] is None for loop in loops for a in loop["accesses"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ownership-ir"))
    output = parser.parse_args().output
    output.mkdir(exist_ok=True, parents=True)
    functions, excluded, sources = {}, [], Counter()
    for path, text in artifacts():
        sources["archive" if "!" in path else "gzip" if path.endswith(".gz") else "plain"] += 1
        if "tt.experimental_" in text:
            excluded.append(path)
            continue
        [symbol] = re.findall(r"tt.func (?:public |private )?@([^ (]+)\(", text)
        digest = fingerprint(text)
        if digest not in functions:
            functions[digest] = dict(symbol=symbol, representative=path, copies=[], baseline_copies=[], loops=inspect(text))
        rec = functions[digest]
        rec["copies"].append(path)
        if symbol in BASELINES and not re.search(r"\.(drf|interval)\d*\.", path) and "/drf.ttgir" not in path:
            rec["baseline_copies"].append(path)
    records = list(functions.values())
    baseline = [r for r in records if r["baseline_copies"]]
    result = dict(sources=dict(sources), excluded=len(excluded), unannotated=sum(len(r["copies"]) for r in records),
                  all_unannotated=statistics(records), baseline=statistics(baseline))
    for name, value in (("summary", result), ("functions", functions), ("excluded", excluded)):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
