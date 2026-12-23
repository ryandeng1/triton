"""Find nearby identical LDG operands even if the total load count changed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess

from optimization_census import HERE, digest, locate, read, save

LOAD = re.compile(r"(/\*[0-9a-f]+\*/)\s+(@!?P\d+\s+)?(LDG\.E[.A-Z0-9]*) R(\d+), "
                  r"(desc\[UR\d+\]\[R(\d+)\.64[^\]]*\])\s*;")
# Allow a few intervening instructions with one scalar or pair destination.
# Treat every unrecognized instruction and label as a boundary.
OTHER = re.compile(r"/\*[0-9a-f]+\*/\s+(PRMT|MOV|IMAD(?:\.WIDE)?|CS2R|FFMA|FMUL|FADD) R(\d+),")


def matches(sass):
    recent = {}
    pairs = []
    for i, line in enumerate(sass.splitlines()):
        if m := LOAD.fullmatch(line.strip()):
            pos, pred, op, dest, address, base = m.groups()
            key = (pred, op, address)
            if key in recent:
                j, start, _ = recent[key]
                if i - j <= 5:
                    pairs.append([start, pos, " ".join([pred.strip() if pred else "", op, address]).strip()])
            recent[key] = (i, pos, int(base))
            width = next((n // 32 for n in (64, 128, 256) if f".{n}" in op.split(".STRONG")[0]), 1)
        elif m := OTHER.match(line.strip()):
            op, dest = m.groups()
            width = 2 if op in ("IMAD.WIDE", "CS2R") else 1
        else:
            recent.clear()
            continue
        # A destination clobbering either half of the address invalidates the pair.
        for key, (_, _, base) in list(recent.items()):
            if int(dest) <= base + 1 and base < int(dest) + width:
                del recent[key]
    return pairs


def dot_broadcasts(src):
    # A syntactic lead only. Only trace rank-2 Ptr broadcasts through an
    # optional loop initializer and an ordinary load directly into tt.dot.
    # The loop update, mask, padding and downstream uses need separate checks.
    broadcasts, loads, hits = {}, {}, []
    for ln, line in enumerate(src.splitlines(), 1):
        if "tt.broadcast " in line and "x!tt.ptr<" in line:
            shapes = re.findall(r"tensor<(\d+)x(\d+)x!tt.ptr", line)
            if len(shapes) == 2:
                (m, n), (mm, nn) = shapes
                if m == "1" and mm != m:
                    broadcasts[line.split()[0]] = "lhs"
                elif n == "1" and nn != n:
                    broadcasts[line.split()[0]] = "rhs"
        if "scf.for " in line and "iter_args(" in line:
            for arg, init in re.findall(r"(%[\w.]+) = (%[\w.]+)", line.split("iter_args(")[1]):
                if init in broadcasts:
                    broadcasts[arg] = broadcasts[init]
        if "tt.load " in line:
            ptr = line.split("tt.load ")[1].split()[0].rstrip(",")
            if ptr in broadcasts:
                loads[line.split()[0]] = broadcasts[ptr]
        if "tt.dot " in line:
            lhs, rhs = line.split("tt.dot ")[1].split(", ")[:2]
            if loads.get(lhs) == "lhs" or loads.get(rhs) == "rhs":
                hits.append(ln)
    return hits


def inspect(job):
    row, cache = job
    ttir = locate(cache, row["key"])[0]
    path = ttir.with_suffix(".cubin")
    src = ttir.read_bytes()
    if digest(src) != row["ttir"]:
        raise ValueError(ttir)
    if digest(path.read_bytes()) != row["cubin"]:
        raise ValueError(path)
    pairs = matches(subprocess.check_output(["nvdisasm", "-c", str(path)], text=True))
    return dict(key=row["key"], site=row["site"], suite=row["suite"], pairs=pairs,
                dot=b"tt.dot " in src, broadcast_dots=dot_broadcasts(src.decode()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, default=HERE / "results/work_screen_final")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, nargs="+", required=True)
    args = p.parse_args()
    rows = [r for g in ("original", "external", "inductor") for r in read(args.screen / f"{g}.json.gz")]
    with ThreadPoolExecutor(max_workers=8) as workers:
        records = list(workers.map(inspect, ((r, args.cache) for r in rows)))
    candidates = [r for r in records if r["pairs"]]
    save(args.output, dict(checked=len(rows), candidates=candidates, dots={
        r["key"]: r["broadcast_dots"] for r in records if r["dot"]}))
    print(len(candidates), "variants", len({r['site'] for r in candidates}), "sites")


if __name__ == "__main__":
    main()
