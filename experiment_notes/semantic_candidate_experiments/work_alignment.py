"""Pair each work_external specialization with a pointer alignment control.

The aligned case assumes every pointer argument is 16-byte aligned at entry.
No scalar stride, extent, offset, pointer disjointness or loaded value gets a
new fact. This is a compile-only sensitivity study. Runtime inputs were not
observed, and using these variants on unaligned pointers would be invalid.
"""
import argparse
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

from optimization_census import digest, locate, save
from work_external import CASES, HERE, SPECS, compile_case

RESULTS = HERE / "results/work_external_final"


def aligned_source(fn, signature, constexprs):
    from triton.compiler.compiler import ASTSource
    attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(fn.arg_names)
             if signature[name].startswith("*")}
    return ASTSource(fn, signature, constexprs=constexprs, attrs=attrs)


def check_pair(old, new, item, control):
    from triton.backends.nvidia.compiler import CUDAOptions
    before, meta0 = old
    after, meta1 = new
    for opt in (*CUDAOptions.__dataclass_fields__, "target", "triton_version"):
        if meta0.get(opt) != meta1.get(opt):
            raise ValueError(f"unexpected metadata difference for {opt}")
    for ext, expected in item["sha256"].items():
        if digest(before.with_suffix(ext).read_bytes()) != expected:
            raise ValueError(f"baseline changed at {before.with_suffix(ext)}")
    if any(item[k] != control[k] for k in item if k != "sha256"):
        raise ValueError(f"changed recipe for {item['site']}")
    # Compare the pre-optimization IR literally, adding only the intended
    # attributes to the public function's pointer arguments in the control.
    baseline = before.with_suffix(".source").read_text()
    result = after.with_suffix(".source").read_text()
    header, = (line for line in baseline.splitlines() if "tt.func public @" in line)
    modified, count = re.subn(r"!tt\.ptr<[^>]+>", r"\g<0> {tt.divisibility = 16 : i32}", header)
    pointers = sorted(n for n, t in item["signature"].items() if t.startswith("*"))
    if not pointers or count != len(pointers) or result != baseline.replace(header, modified, 1):
        raise ValueError(f"unexpected source IR change in {item['site']}")
    return dict(pointer_divisibility=16, pointer_args=pointers, original_sha256=item["sha256"],
                original_source_ir=digest(baseline.encode()), aligned_source_ir=digest(result.encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("/tmp/semantic-survey-cache"))
    parser.add_argument("--baseline", type=Path, default=Path("/tmp/work-external-cache"))
    parser.add_argument("--index", type=Path, default=RESULTS / "index.json")
    parser.add_argument("--cache", type=Path, default=Path("/tmp/work-align-cache"))
    parser.add_argument("--output", type=Path, default=RESULTS / "alignment.json")
    args = parser.parse_args()
    os.environ["TRITON_CACHE_DIR"] = str(args.cache.resolve())
    import triton.compiler

    index = json.loads(args.index.read_text())
    remaining = {(row["package"], row["function"]): k for k, row in index.items()}
    pairs = {}
    for spec in SPECS:
        for case in CASES[spec["name"]]:
            original = remaining.pop((spec["name"], case[1]))
            old = locate([args.baseline], original)
            with patch.object(triton.compiler, "ASTSource", aligned_source):
                key, control = compile_case(spec, case, args.sources.resolve())
            if key in index or key in pairs:
                raise ValueError(f"unexpected duplicate cache key {key}")
            verified = check_pair(old, locate([args.cache], key), index[original], control)
            pairs[key] = dict(**control, original_key=original, **verified)
            print(len(pairs), control["site"], key[:10], flush=True)
    if remaining or len(index) != len(pairs):
        raise ValueError("incomplete set of pairs")
    save(args.output, pairs)


if __name__ == "__main__":
    main()
