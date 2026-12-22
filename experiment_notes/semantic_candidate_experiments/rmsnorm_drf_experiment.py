#!/usr/bin/env python3
"""Compare baseline, race-freedom LICM and explicit immutable-gamma LICM.

Run from the Triton checkout with a local CUDA build::

    python experiment_notes/semantic_candidate_experiments/rmsnorm_drf_experiment.py --output /tmp/drf-study

All three variants use the same extracted AITER forward kernel and BF16 inputs.
Compare both identical launches and independent launch tuning (including one
program per row). Timings cover warmed CUDA graph replay of the kernel only.
The largest case includes a grid where earlier immutable LICM lost occupancy.
"""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

import rmsnorm_experiment as common


def gamma_trace(ir):
    """Trace the weight pointer through this kernel's TTGIR and locate each load."""
    pointers = {"%g_ptr", "%arg2"}
    trace = []
    for number, line in enumerate(ir.splitlines(), 1):
        if "scf.if " in line:
            trace.append(("if", number))
        elif "} else {" in line:
            trace.append(("else", number))
        elif "scf.for " in line:
            trace.append(("for", number))
        match = re.search(r"(%\w+) = (tt\.splat|tt\.addptr|ttg\.convert_layout|tt\.load) (%\w+)", line)
        if match and match[3] in pointers:
            if match[2] == "tt.load":
                trace.append(("load_gamma", number))
            else:
                pointers.add(match[1])
    return trace


def compile_variants(arguments, grid, output, warps):
    original = rmsnorm_forward_original.warmup(*arguments, grid=grid, num_warps=warps, enable_drf_licm=False)
    drf = rmsnorm_forward_original.warmup(*arguments, grid=grid, num_warps=warps, enable_drf_licm=True)
    variants = {"original": original, "drf": drf, "immutable": common.contract_kernel(original, warps)}
    expected = {
        "original": ["for", "load_gamma"],
        "drf": ["if", "load_gamma", "for", "else", "for", "load_gamma"],
        "immutable": ["load_gamma", "for"],
    }
    code = {}
    for name, kernel in variants.items():
        kernel._init_handles()
        directory = output / "kernels" / kernel.hash
        if not directory.exists():
            common.save_kernel(kernel, directory)
        assert kernel.metadata.enable_drf_licm == (name == "drf")
        assert ("tt.experimental_immutable" in kernel.asm["ttir"]) == (name == "immutable")
        assert "tt.experimental_alias_group" not in kernel.asm["ttir"]
        trace = gamma_trace(kernel.asm["ttgir"])
        if [event for event, _ in trace] != expected[name]:
            raise AssertionError(f"Unexpected {name} gamma placement {trace}, see {directory / 'kernel.ttgir'}")
        code[name] = dict(kernel=kernel.hash, ttgir_trace=trace, registers=kernel.n_regs,
                          spills=kernel.n_spills, shared_bytes=kernel.metadata.shared,
                          ttgir_sha256=common.sha256(kernel.asm["ttgir"].encode()),
                          cubin_sha256=common.sha256(kernel.asm["cubin"]))
    assert drf.asm["ttir"] == original.asm["ttir"]
    assert drf.asm["cubin"] != original.asm["cubin"]
    return variants, code


def run_case(m, n, programs, seed, args, timed, warps=4, choices=None):
    torch.manual_seed(seed)
    x = torch.randn((m, n), device="cuda", dtype=torch.bfloat16)
    gamma = torch.randn(n, device="cuda", dtype=x.dtype)
    inputs = (x.clone(), gamma.clone())
    buffers = {"y": common.guarded((m, n), x.dtype), "rsigma": common.guarded((m,), torch.float32)}
    y, rsigma = buffers["y"]["value"], buffers["rsigma"]["value"]
    arguments = (x, y, gamma, rsigma, n, n, m, n, 1e-6, triton.next_power_of_2(n), False)
    # A change in warp count can change the reduction order. Compare each
    # candidate bitwise to the original at its own launch, then to FP64 math.
    fixed = (programs, warps)
    launches, code = {}, {}
    for config in sorted({fixed, *(choices or {}).values()}):
        count, num_warps = config
        grid = (count, 1, 1)
        variants, code[config] = compile_variants(arguments, grid, args.output, num_warps)
        launches[config] = {name: (lambda call=kernel[grid]: call(*arguments)) for name, kernel in variants.items()}

    def validate(functions):
        for name, fn in functions.items():
            y.fill_(float("nan"))
            rsigma.fill_(float("nan"))
            fn()
            common.assert_guards(buffers)
            assert torch.equal(x, inputs[0]) and torch.equal(gamma, inputs[1]), name
            if name == "original":
                reference = (y.clone(), rsigma.clone())
            else:
                for actual, expected in zip((y, rsigma), reference):
                    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name

    xd = x.double()
    ref_r = torch.rsqrt(xd.square().mean(-1) + 1e-6)
    ref_y = xd * ref_r[:, None] * gamma.double()
    checks = {}
    for config, functions in launches.items():
        validate(functions)
        checks[str(config)] = dict(y=common.validate_close(y, ref_y, .02, .02),
                                   rsigma=common.validate_close(rsigma, ref_r, 2e-6, 2e-6))
    del xd, ref_r, ref_y
    timing = tuned_timing = None
    if timed:
        timing = common.paired_timings(launches[fixed], args, seed + 100003 * m + n + programs)
        if choices:
            tuned = {name: launches[config][name] for name, config in choices.items()}
            tuned_timing = common.paired_timings(tuned, args, seed + 200003 * m + n)
        for functions in launches.values():
            validate(functions)
    return dict(rows=m, width=n, programs=programs, warps=warps, seed=seed, variants=code[fixed], fp64=checks,
                tuned_timing=tuned_timing, bitwise_equal=True, guards_intact=True, inputs_unchanged=True, timing=timing)


def main():
    global torch, triton, rmsnorm_forward_original
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--graph-repeats", type=int, default=64)
    parser.add_argument("--warmup-ms", type=float, default=100)
    parser.add_argument("--expanded", action="store_true",
                        help="Include intermediate grids, two-warp launches and the held-out 8192x2048 workload")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds")
    if args.rounds < 1 or args.graph_repeats < 1 or args.warmup_ms < 0:
        parser.error("Use positive rounds and graph repeats, and nonnegative warmup time")

    import torch
    import triton
    import triton._C.libtriton as libtriton
    from rmsnorm_kernels import rmsnorm_forward_original

    common.torch, common.triton = torch, triton
    root = Path(__file__).resolve().parent
    provenance = json.loads((root / "vendor/aiter/provenance.json").read_text())
    assert common.sha256((root / "rmsnorm_kernels.py").read_bytes()) == provenance["extracted_kernels_sha256"]
    args.output.mkdir(parents=True, exist_ok=False)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    with open(libtriton.__file__, "rb") as native:
        compiler_hash = hashlib.file_digest(native, "sha256").hexdigest()
    sources = ["lib/Analysis/GlobalMemoryEffects.cpp", "include/triton/Analysis/GlobalMemoryEffects.h",
               "lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp",
               "include/triton/Dialect/Triton/Transforms/Passes.td", "python/src/passes.cc",
               "third_party/nvidia/backend/compiler.py"]
    fingerprints = {path: common.sha256((root.parents[1] / path).read_bytes()) for path in sources}
    cases = [(4096, 1024, 4 * sms), (4096, 4096, 4 * sms), (16384, 4096, 32 * sms)]
    if args.expanded:
        cases.append((8192, 2048, 4 * sms))
    common.write_json(args.output / "environment.json", dict(
        device=torch.cuda.get_device_name(), sm_count=sms, torch=torch.__version__, triton=triton.__version__,
        libtriton_sha256=compiler_hash, compiler_sources_sha256=fingerprints, aiter=provenance, cases=cases,
        args=vars(args), cuda=torch.version.cuda, capability=torch.cuda.get_device_capability(),
        driver_sha256=common.sha256(Path(__file__).read_bytes()),
        helpers_sha256=common.sha256(Path(common.__file__).read_bytes())))
    # Same masked-width specialization, one program vs many (including empty programs).
    checks = [run_case(31, 1008, grid, args.seeds[0], args, False) for grid in (1, 4 * sms)]
    common.write_json(args.output / "boundaries.json", checks)
    results = []
    for m, n, programs in cases:
        counts = {sms, 4 * sms, m, programs}
        if args.expanded:
            counts.update(multiplier * sms for multiplier in (5, 8, 16))
        warp_counts = (2, 4, 8) if args.expanded else (4, 8)
        screen = [run_case(m, n, count, max(args.seeds) + 1, args, True, warps)
                  for count in sorted(counts) for warps in warp_counts]
        choices = {}
        for name in ("original", "drf", "immutable"):
            best = min(screen, key=lambda r: r["timing"]["median_us"][name])
            choices[name] = (best["programs"], best["warps"])
        runs = [run_case(m, n, programs, seed, args, True, choices=choices) for seed in args.seeds]
        ratios = {k: {v: statistics.median(r[k]["speedup_over_original"][v] for r in runs)
                      for v in ("drf", "immutable")} for k in ("timing", "tuned_timing")}
        results.append(dict(rows=m, width=n, programs=programs, screen=screen, choices=choices,
                            median_speedup=ratios, runs=runs))
        common.write_json(args.output / "results.json", results)
        print(f"{m}x{n}, grid {programs}, median speedup {ratios}", flush=True)


if __name__ == "__main__":
    main()
