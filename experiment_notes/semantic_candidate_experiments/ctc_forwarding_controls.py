"""Separate CTC state forwarding, deferred stores, and barrier removal.

Run `python ctc_forwarding_controls.py --check` to compile and validate every
variant at four and eight warps on CUDA. On an idle GPU, run
`python ctc_forwarding_controls.py --output /tmp/ctc_controls.json`
to measure paired ratios. All variants disable the native forwarding pass.

With label hoisting fixed, compare hoist to fh for forwarding alone, fh to
held for deferred scratch writes, then held to both for removing barriers.
"""

from hashlib import sha256
import linecache
from pathlib import Path
from statistics import median

import torch
import triton

import ctc_forwarding_experiment as ctc


def controls():
    fns, upstream = ctc.kernels()
    h, b = fns["hoist"].src, fns["both"].src
    # Interpose forwarding only, retaining the explicit label hoist.
    fs = (
        h[: h.index("        prev0 =")]
        + b[b.index("        prev0 =") : b.index("        acc =")]
        + h[h.index("        acc =") :]
    )
    # Restore both original barrier sites on the variant with sunk stores.
    hs = b.replace("    prev_target_index =", "    _debug_barrier()\n    prev_target_index =")
    hs = hs.replace("        previous = prev0", "        previous = prev0\n        _debug_barrier()")
    assert all(s.count("_debug_barrier()") == 3 for s in (h, fs, hs)) and b.count("_debug_barrier()") == 1
    code = "@triton.jit\n" + fs.replace("ctc_hoist(", "ctc_forward_hoist(")
    code += "\n@triton.jit\n" + hs.replace("ctc_both(", "ctc_held(")
    file = "<ctc-controls>"
    linecache.cache[file] = (len(code), None, code.splitlines(True), file)
    env = dict(fns["hoist"].fn.__globals__)
    exec(compile(code, file, "exec"), env)
    kept = {k: fns[k] for k in ("base", "alias", "hoist", "both")}
    kept.update(fh=env["ctc_forward_hoist"], held=env["ctc_held"])
    return kept, upstream, sha256(code.encode()).hexdigest()


def main():
    args = ctc.parse_args(__doc__)
    torch.set_num_threads(1)
    fns, upstream, generated = controls()
    hashes = {
        Path(p).name: ctc.common.sha(p)
        for p in (
            ctc.native.__file__,
            __file__,
            ctc.__file__,
            ctc.common.__file__,
            ctc.SOURCE,
        )
    }
    report = dict(
        pin=ctc.PIN,
        hashes=hashes,
        generated=generated,
        upstream=upstream,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
        options=ctc.OPTIONS,
        groups=ctc.GROUPS,
        repetitions=ctc.REPS,
        cases=[],
    )
    for case in ctc.CASES:
        builds = ctc.build(fns, case, [4, 8])
        if args.check:
            ctc.trial(case, builds, 50701)
            print("checked", case, "at four and eight warps", flush=True)
            continue
        rows = []
        for seed in (50701, 50703, 50707):
            rows.append(ctc.trial(case, builds, seed, 13, list(builds[0])))
        us = {k: median(r["timing"]["median_us"][k] for r in rows) for k in builds[0]}
        ratios = {}
        for w in (4, 8):
            for left, right in [
                ("alias", "both"),
                ("hoist", "fh"),
                ("fh", "held"),
                ("held", "both"),
                ("hoist", "both"),
            ]:
                pair = []
                for row in rows:
                    s = row["timing"]["samples_us"]
                    pair.append(median(a / b for a, b in zip(s[f"{left}.{w}"], s[f"{right}.{w}"], strict=True)))
                ratios[f"{left}/{right}.{w}"] = median(pair)
        print(case, us, ratios, flush=True)
        report["cases"].append(dict(case=case, evidence=builds[1], trials=rows, us=us, ratios=ratios))
    assert hashes[Path(ctc.native.__file__).name] == ctc.common.sha(ctc.native.__file__)
    if args.output:
        ctc.common.write(args.output, report)


if __name__ == "__main__":
    main()
