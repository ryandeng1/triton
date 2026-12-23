"""Recompile matching cached TTIR with the first recorded set of scalar integer values."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import re
import tempfile

from optimization_census import ARCHIVE, ENV, configure_replay, digest, locate, read, save
from work_screen import ORIGINAL, measure


def replace_scalars(text, signature, values):
    if text.count("tt.func ") != 1 or "tt.func public " not in text:
        return None, "non_single_entry"
    if len(signature) != len(values):
        return None, "argument_count"
    header, sep, rest = text.partition("tt.func public ")
    line, _, body = rest.partition("\n")
    names = re.findall(r"(%[a-zA-Z0-9_.$-]+): ([^ ,)]+)", line)
    args = [(t, v) for t, v in zip(signature, values) if t != "constexpr"]
    if len(names) != len(args) or any(not isinstance(t, str) for t, _ in args):
        return None, "non_flat_signature"
    constants, mapping = [], {}
    for i, ((name, typ), (arg, value)) in enumerate(zip(names, args)):
        if arg not in ("i32", "i64"):
            continue
        if typ != arg or type(value) is not int or not -(1 << (int(arg[1:])-1)) <= value < (1 << (int(arg[1:])-1)):
            return None, "type_mismatch"
        const = f"%fixed_arg_{i}"
        if const in text:
            raise ValueError("name collision")
        body, changes = re.subn(re.escape(name) + r"(?![A-Za-z0-9_.$-])", const, body)
        if changes:
            constants.append(f"    {const} = arith.constant {value} : {typ}\n")
            mapping[name] = value
    if not constants:
        return None, "no_used_integer"
    return header + sep + line + "\n" + "".join(constants) + body, mapping


def compile_one(row, src, temp):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import CUDABackend

    target = GPUTarget(**row["target"])
    backend = CUDABackend(target)
    opts = backend.parse_options({k: tuple(v) if isinstance(v, list) else v for k, v in row["options"].items()})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    (temp / "in.ttir").write_text(src)
    mod = ir.parse_mlir_module(str(temp / "in.ttir"), ctx)
    mod.context = ctx
    meta = {}
    backend.make_ttgir(mod, meta, opts, target.arch)
    llir = backend.make_llir(mod, meta, opts, target.arch)
    ptx = backend.make_ptx(llir, meta, opts, target.arch)
    cubin = backend.make_cubin(ptx, meta, opts, target.arch)
    path = temp / "out.cubin"
    path.write_bytes(cubin)
    stats, code = measure(path)
    return dict(stats=stats, code=code, shared=meta["shared"], cubin=digest(cubin))


def compare(job):
    r, path, signature, launch = job
    configure_replay(r)
    src = path.read_text()
    if digest(src.encode()) != r["ttir"]:
        raise ValueError(path)
    out = dict(site=r["site"], suite=r["suite"], key=r["key"], case=launch["case"])
    modified, details = replace_scalars(src, signature, launch["args"])
    if not modified:
        return dict(out, skip=details)
    with tempfile.TemporaryDirectory() as tmp:
        results = [compile_one(r, code, Path(tmp)) for code in (src, modified)]
    return dict(out, values=details, base=results[0], fixed=results[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.environ[ENV] = "0"
    archive = {k: read(ARCHIVE/k/"capture.json.gz") for k in ("operators", "tests")}
    jobs = []
    for r in read(ORIGINAL):
        if r["suite"] not in archive:
            continue
        a = archive[r["suite"]]
        launch = next(item for item in a["launches"] if item["binary"] == r["key"])
        jobs.append((r, locate(args.cache, r["key"])[0], a["binaries"][r["key"]]["signature"], launch))
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(compare, jobs))
    print(Counter(row.get("skip", "paired") for row in results))
    save(args.output, results)


if __name__ == "__main__":
    main()
