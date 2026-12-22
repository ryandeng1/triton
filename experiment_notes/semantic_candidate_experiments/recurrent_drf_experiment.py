#!/usr/bin/env python3
"""Measure replicated-read LICM on the pinned AITER recurrent update.

Run with --output pointing to a new directory. Every timed invocation includes
state reset, every timestep output and the final indexed state update.
"""

import argparse
import copy
import hashlib
import json
import re
import statistics
from pathlib import Path

import cross_kernel_pipeline_experiment as common
import recurrent_licm_experiment as prior

PIN = prior.ROOT / "results/recurrent_licm_final"
SCREEN = 93103
FRESH = (94111, 95131, 96137)
REPETITIONS = 8
FAMILIES = ("baseline", "drf", "alias")


def trace(ir, family):
    """Locate the two scalar reads and follow grid.y into the versioning branch."""
    roots = {"%A_log": "A_log", "%arg0": "A_log", "%dt_bias": "dt_bias", "%arg2": "dt_bias"}
    by_y, log_values = set(), set()
    lines = {k: [] for k in ("grid_y", "guard_y", "else", "loop", "A_log", "dt_bias", "exp_A_log")}
    for i, line in enumerate(ir.splitlines(), 1):
        if "scf.for " in line:
            lines["loop"].append(i)
        if "} else {" in line:
            lines["else"].append(i)
        branch = re.search(r"scf\.if (%\w+)", line)
        if branch and branch[1] in by_y:
            lines["guard_y"].append(i)
        match = re.search(r"(%\w+) = ([\w.]+) (.*)", line)
        if not match:
            continue
        result, op, args = match.groups()
        operands = re.findall(r"%\w+", args)
        if op == "tt.get_num_programs" and args.startswith("y"):
            by_y.add(result)
            lines["grid_y"].append(i)
        if op.startswith("arith.") and by_y.intersection(operands):
            by_y.add(result)
        if op == "tt.addptr" and operands[0] in roots:
            roots[result] = roots[operands[0]]
        if op == "tt.load" and operands[0] in roots:
            param = roots[operands[0]]
            lines[param].append(i)
            if param == "A_log":
                log_values.add(result)
        if op == "math.exp" and operands[0] in log_values:
            lines["exp_A_log"].append(i)
    loops = lines["loop"]
    assert len(loops) == (2 if family == "drf" else 1), (family, lines)
    for name in ("A_log", "dt_bias"):
        loads = lines[name]
        if family == "drf":
            assert len(loads) == 2 and lines["guard_y"][0] < loads[0] < loops[0] < loops[1] < loads[1], lines
            assert any(loops[0] < i < loops[1] for i in lines["else"]), lines
        else:
            assert len(loads) == 1 and (loads[0] < loops[0]) == (family == "alias"), lines
    return lines


def compile_case(case, data, fn):
    import torch
    import triton
    from triton.compiler import ASTSource
    from triton.experimental.semantic_contracts.native import _signature

    builds, evidence = {}, {}
    for bv, warps, stages in prior.CONFIGS:
        args = prior.arguments(case, data, bv)
        grid = (1, triton.cdiv(case["V"], bv), data["N"] * case["HV"])
        options = dict(common.BASE_OPTIONS, num_warps=warps, num_stages=stages, enable_drf_licm=False)
        baseline = fn.warmup(*args, grid=grid, **options)
        drf = fn.warmup(*args, grid=grid, **dict(options, enable_drf_licm=True))
        assert drf.asm["ttir"] == baseline.asm["ttir"]
        assert "tt.experimental_" not in str(baseline.src.attrs)
        groups = {i: int(i in (9, 10)) for i, x in enumerate(args) if isinstance(x, torch.Tensor)}
        common.allocation_contract(args, groups)
        attrs = copy.deepcopy(baseline.src.attrs)
        for i, group in groups.items():
            attrs.setdefault((i,), []).append(("tt.experimental_alias_group", group))
        source = ASTSource(fn, baseline.src.signature, constexprs=baseline.src.constants, attrs=attrs)
        alias = triton.compile(source, target=baseline.metadata.target, options=dict(options, enable_contract_licm=True))
        for family, kernel in zip(FAMILIES, (baseline, drf, alias)):
            key = f"{family}.bv{bv}"
            kernel._init_handles()
            ttir, ir = kernel.asm["ttir"], kernel.asm["ttgir"]
            assert ("tt.experimental_alias_group" in ttir) == (family == "alias")
            assert "tt.experimental_immutable" not in ttir
            assert kernel.metadata.enable_drf_licm == (family == "drf")
            assert kernel.metadata.enable_contract_licm == (family == "alias")
            evidence[key] = dict(**common.resources(kernel), config=[bv, warps, stages], grid=grid,
                                 ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                                 ttgir_sha256=hashlib.sha256(ir.encode()).hexdigest(),
                                 ttgir_lines=trace(ir, family), multiple_y_programs=grid[1] > 1)
            builds[key] = (kernel, grid, bv, groups, tuple(map(_signature, args)))
    return builds, evidence


def validate(case, data, builds):
    import torch
    from triton.experimental.semantic_contracts.native import _signature

    # Compare each configuration with its own baseline. Changing BV and warp
    # count can change reduction order. FP64 references cover the entire state.
    calls, checks = {}, {}
    dst, src = (data[k][1:data["N"] + 1] for k in ("h0_source", "initial"))
    for key, (kernel, grid, bv, groups, signature) in builds.items():
        args = prior.arguments(case, data, bv)
        assert tuple(map(_signature, args)) == signature
        common.allocation_contract(args, groups)

        def invoke(run=kernel[grid], args=args):
            dst.copy_(src)
            run(*args)

        calls[key] = invoke
        data["h0_source"].copy_(data["initial"])
        data["o"].fill_(float("nan"))
        invoke()
        out, state = data["o"].cpu(), data["h0_source"].cpu()
        torch.testing.assert_close(out.double(), data["reference"], atol=0.0004, rtol=0.002)
        torch.testing.assert_close(state.double(), data["reference_state"], atol=0.0005, rtol=0.003)
        storage = data["output_storage"]
        assert (storage[:64] == 17).all() and (storage[-64:] == 17).all()
        if key.startswith("baseline."):
            reference = (bv, out, state)
        assert bv == reference[0] and torch.equal(out.view(torch.uint8), reference[1].view(torch.uint8)), key
        assert torch.equal(state.view(torch.uint8), reference[2].view(torch.uint8)), key
        checks[key] = dict(max_output_error=(out.double() - data["reference"]).abs().max().item(),
                           max_state_error=(state.double() - data["reference_state"]).abs().max().item(),
                           output_guards=True, bitwise_vs_same_config=True)
    return calls, checks


def trial(case, data, builds, seed, rounds, names):
    import torch

    calls, checks = validate(case, data, builds)
    timing = common.measure({k: calls[k] for k in names}, REPETITIONS, rounds, seed + 1)
    for name, original in data["cpu"].items():
        assert torch.equal(data[name].cpu(), original), name
    return dict(seed=seed, validation=checks, inputs_unchanged=True, timing=timing)


def study(case, fn, output):
    data = prior.data(case, SCREEN)
    builds, evidence = compile_case(case, data, fn)
    screen = trial(case, data, builds, SCREEN, 7, builds)
    times = screen["timing"]["median_us"]
    best = {f: min((k for k in builds if k.startswith(f + ".")), key=times.get) for f in FAMILIES}
    drf = best["drf"]
    pairs = dict(drf_vs_baseline=(best["baseline"], drf), alias_vs_baseline=(best["baseline"], best["alias"]),
                 drf_vs_alias=(best["alias"], drf), drf_vs_same_baseline=(drf.replace("drf", "baseline"), drf),
                 drf_vs_same_alias=(drf.replace("drf", "alias"), drf))
    names = sorted({k for pair in pairs.values() for k in pair})
    for key in names:
        common.retain(output, case, key, builds[key][0])
    print(case["id"], best, flush=True)
    confirmations = []
    for seed in FRESH:
        run = trial(case, prior.data(case, seed), builds, seed, 13, names)
        samples = run["timing"]["samples_us"]
        run["speedups"] = {k: statistics.median(x / y for x, y in zip(samples[a], samples[b]))
                           for k, (a, b) in pairs.items()}
        confirmations.append(run)
        print(case["id"], seed, run["speedups"], flush=True)
    common.write(output / f"{case['id']}.json", dict(case=case, evidence=evidence, screen=screen, selection=best,
                                                     pairs=pairs, confirmations=confirmations))
    speedups = {k: [r["speedups"][k] for r in confirmations] for k in pairs}
    return dict(case=case["id"], selection=best, pairs=pairs, speedups=speedups,
                median_speedup={k: statistics.median(v) for k, v in speedups.items()},
                median_us={k: statistics.median(r["timing"]["median_us"][k] for r in confirmations) for k in names},
                evidence={k: evidence[k] for k in names}, validation_count=len(builds) * (1 + len(FRESH)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import triton
    import triton._C.libtriton as native

    path = PIN / "kernels.py"
    # Check the full source against the previous measured copy, independent of Python's AST printer.
    pin = json.loads((PIN.parent / "contract_pipeline_final/provenance.json").read_text())
    assert pin["revision"] == prior.SHA and common.sha(path) == pin["copied_source_sha256"]
    fn = getattr(prior.load_module(path), prior.NAME)
    args.output.mkdir(parents=True, exist_ok=False)
    compiler = common.sha(native.__file__)
    common.write(args.output / "environment.json", dict(
        gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(), cuda=torch.version.cuda,
        torch=torch.__version__, triton=triton.__version__, libtriton_sha256=compiler, source_sha256=common.sha(path),
        driver_sha256=common.sha(__file__), oracle_sha256=common.sha(prior.__file__), common_sha256=common.sha(common.__file__),
        aiter_revision=prior.SHA, source=prior.KERNEL_PATH, configs=prior.CONFIGS, base_options=common.BASE_OPTIONS,
        graph_repetitions=REPETITIONS, screen_seed=SCREEN, confirmation_seeds=FRESH, screen_rounds=7, confirmation_rounds=13,
        selection="Lowest median per family across the four configurations, frozen before confirmation.",
        timing="Shuffled CUDA graph rounds, including state reset on every call. Median paired ratios per seed."))
    cases = [c for c in prior.CASES if c["id"] in ("upstream1024", "upstream500")]
    assert len(cases) == 2
    records = [study(case, fn, args.output) for case in cases]
    assert compiler == common.sha(native.__file__)
    common.write(args.output / "summary.json", dict(records=records, libtriton_sha256=compiler))


if __name__ == "__main__":
    main()
