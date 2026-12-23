"""Inspect SM100 machine code and link it to baseline optimization diagnostics."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import re
import subprocess

from optimization_census import HERE, ENV, configure_replay, digest, locate, process, read, save

ORIGINAL = HERE / "results/optimization_census_final/decisions.json.gz"
# Keep predicates, opcodes and operands. Exclude instruction addresses and NOPs.
LINE = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+(?:(@!?U?P\w+)\s+)?([A-Z][A-Z0-9_.]*)\s+([^;]*)\s*;", re.M)


def measure(cubin):
    sass = subprocess.check_output(["nvdisasm", "-c", str(cubin)], text=True)
    counts = Counter()
    instructions = []
    for pred, opcode, args in LINE.findall(sass):
        op = opcode.split(".")[0]
        if op == "NOP":
            continue
        instructions.append((pred, opcode, args.strip()))
        counts["total"] += 1
        if op in ("LDG", "STG"):
            counts["global"] += 1
            counts["global_pred"] += bool(pred)
            counts["global_wide"] += bool(re.search(r"\.(64|128|256)(\.|$)", opcode))
            counts["global_subword"] += bool(re.search(r"\.[SU]?(8|16)(\.|$)", opcode))
        if op in ("LDL", "STL"):
            counts["local"] += 1
        if op in ("LDS", "STS", "LDSM", "STSM"):
            counts["shared"] += 1
        if op in ("ATOM", "ATOMG", "ATOMS", "RED", "REDG"):
            counts["atomic"] += 1
        if op in ("ISETP", "UISETP", "PLOP3", "UPLOP3", "ISET", "SEL", "USEL"):
            counts["int_test_select"] += 1
        if op in ("IADD3", "UIADD3", "LEA", "ULEA", "IMAD", "UIMAD", "SHF", "USHF", "LOP3", "ULOP3"):
            counts["int_math"] += 1
        if op in ("SHFL", "REDUX", "VOTE"):
            counts["warp"] += 1
        if op == "BAR" and ".SYNC" in opcode:
            counts["bar_sync"] += 1
        if op in ("LDGSTS", "UTMALDG", "UTMASTG", "UTMAREDG", "CPASYNC"):
            counts["async"] += 1
    if not instructions or counts["bar_sync"] != sass.count("BAR.SYNC"):
        raise ValueError(f"unexpected disassembly format {cubin}")
    return dict(counts), digest(json.dumps(instructions).encode())


def one(item):
    row, path, meta = item
    path = Path(path)
    data = path.read_bytes()
    if digest(data) != row["ttir"]:
        raise ValueError(f"unexpected input {path}")
    if "events" not in row:
        # Use JIT options, restoring tuples serialized by the cache.
        from triton.backends.nvidia.compiler import CUDAOptions
        opts = {k: tuple(v) if isinstance(v, list) else v for k, v in meta.items()
                if k in CUDAOptions.__dataclass_fields__ and k != "extern_libs"}
        ttgir = path.with_suffix(".ttgir").read_text()
        opts["num_warps"] = int(re.search(r'"ttg.num-warps" = (\d+)', ttgir)[1])
        info = process(dict(row, target=meta["target"], path=str(path), options=opts,
                            environment={"ALLOW_LHS_TMEM_LAYOUT_CONVERSION": meta.get("ALLOW_LHS_TMEM_LAYOUT_CONVERSION", "false")}))
        if "error" in info:
            raise ValueError((path, info))
        row.update(info)
    configure_replay(row)
    text = data.decode()
    cubin = path.with_suffix(".cubin")
    stats, code = measure(cubin)
    events = Counter()
    for stage, outcome, reason, op, _, n in row["events"]:
        events[f"{stage}/{outcome}/{reason}"] += n
    return dict(suite=row["suite"], site=row["site"], key=row["key"], ttir=row["ttir"],
                ttgir_match=row["ttgir"] == row["cached_ttgir"], shared_bytes=meta["shared"],
                cubin=digest(cubin.read_bytes()), code=code, stats=stats, decisions=events,
                loops=text.count("scf.for ") + text.count("scf.while "),
                family=row.get("family"), target=meta["target"]["arch"])


def prepare(args):
    if not args.index:
        inputs = [r for r in read(ORIGINAL) if r["suite"] != "language_tests"]
    else:
        inputs = []
        for key, item in json.loads(args.index.read_text()).items():
            path, meta = locate(args.cache, key)
            inputs.append(dict(key=key, suite=item.get("package", "inductor"), family=item["family"],
                               site=item["site"], ttir=digest(path.read_bytes())))
    for row in inputs:
        path, meta = locate(args.cache, row["key"])
        yield row, path, meta


def flags(r):
    s, events = r["stats"], r["decisions"]
    out = {k: 1 for k, v in s.items() if v}
    for k in ("int_test_select", "int_math", "shared", "warp", "global_pred"):
        out[k + "_10pct"] = int(s.get(k, 0) * 10 >= s["total"])
    out["int_ops_25pct"] = int((s.get("int_math", 0) + s.get("int_test_select", 0)) * 4 >= s["total"])
    out["loop"] = int(bool(r["loops"]))
    for name, prefix in (
            ("unresolved_reuse", "load_reuse/rejected/"),
            ("unproven_stability", "licm_load/rejected/unproven_memory_stability"),
            ("alias_query", "global_independence/rejected/read_write_distinct_arguments"),
            ("lost_pipeline", "pipeline_memory/rejected/"),
            ("lost_partition", "partition_memory/rejected/schedule_cleared"),
            ("scheduled", "pipeline_schedule/accepted/"),
            ("narrow_async", "pipeline_load/rejected/async_width_under_32_bits")):
        out[name] = int(any(e.startswith(prefix) for e in events))
    return out


def score(rows):
    groups = defaultdict(list)
    for row in rows:
        suite = "triton_kernels" if row["suite"] in ("tests", "kernel_tests") else row["suite"]
        groups[(suite, row["site"])].append(row)
    metrics = sorted({key for r in rows for key in flags(r)})
    table = []
    for (suite, site), rs in sorted(groups.items()):
        counts = Counter()
        for r in rs:
            counts.update(flags(r))
        table.append(dict(suite=suite, site=site, variants=len(rs),
                          **{k: counts[k] for k in metrics}))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, nargs="+")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.environ[ENV] = "1"
    jobs = list(prepare(args))
    print(len(jobs), "inputs", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as workers:
        results = list(workers.map(one, jobs, chunksize=4))
    save(args.output, results)
    print(len(results), "records", len({r["site"] for r in results}), "sites")


if __name__ == "__main__":
    main()
