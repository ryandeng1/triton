#!/usr/bin/env python3
"""Measure DRF register promotion on the unchanged FlagGems orgqr kernel.

Run from a local Triton CUDA build with --output pointing to a new directory.
All timed launches use contiguous batch-major, row-major FP32 storage. Also
validate a column-major output at the provider launch for each shape and seed.
The kernel initializes Q itself on each invocation. Timings exclude geqrf,
the FP64 oracle, host wrappers, allocation, compilation and launch selection.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import median

import torch
import triton
import triton._C.libtriton as native
from triton.experimental.semantic_contracts.native import _signature
from triton.runtime.errors import OutOfResources

import cross_kernel_pipeline_experiment as common
from vendor.ownership import orgqr

# Batch, rows, columns. All N reflectors are applied, including the final
# one-column tile of the masked case. The last case has no peer at width 32.
SHAPES = ((512, 64, 64), (256, 128, 128), (384, 95, 65), (1024, 32, 32))
CONFIGS = tuple(product((8, 16, 32), (1, 2, 4, 8)))
PROVIDER = (32, 4)
SCREEN, FRESH = 20353, (31513, 42701, 53917)
REPEATS, SCREEN_ROUNDS, CONFIRM_ROUNDS = 8, 7, 13
ATOL, RTOL = 3e-6, 2e-5
GUARD = -123.25


def prepare(shape, seed):
    # Compute the oracle from the exact packed FP32 reflectors and scalar
    # factors consumed by the kernel, avoiding QR sign convention differences.
    matrix = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    inp, tau = (x.contiguous() for x in torch.geqrf(matrix))
    reference = torch.linalg.householder_product(inp.double(), tau.double()).cuda()
    storage = torch.full((matrix.numel() + 256,), GUARD, device="cuda", dtype=torch.float32)
    return inp.cuda(), tau.cuda(), storage, reference


def arguments(data, width, column):
    inp, tau, storage, _ = data
    batch, m, n = inp.shape
    out = storage[128:-128]
    out = out.view(batch, n, m).transpose(1, 2) if column else out.view(batch, m, n)
    return (inp, tau, out, m, n, tau.shape[-1], inp.stride(0), tau.stride(0), *out.stride(),
            triton.next_power_of_2(m), width)


def trace(ir):
    """Count each timestep loop's memory operations separately from its fallback."""
    lines, loops = ir.splitlines(), []
    for i, line in enumerate(lines):
        if "scf.for " not in line:
            continue
        indent = len(line) - len(line.lstrip())
        end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith(" " * indent + "}"))
        body = "\n".join(lines[i + 1:end])
        loops.append(dict(line=i + 1, loads=body.count("tt.load "), stores=body.count("tt.store "),
                          iter_args="iter_args(" in line))
    return dict(loops=loops, total_loads=ir.count("tt.load "), total_stores=ir.count("tt.store "),
                ifs=ir.count("scf.if "), grid_y_queries=ir.count("tt.get_num_programs y"),
                has_store_free_carried_loop=any(not loop["stores"] and loop["iter_args"] for loop in loops))


def compile_case(report, data, output):
    builds = {}
    batch, _, n = report["shape"]
    for column, (width, warps) in [(False, c) for c in CONFIGS] + [(True, PROVIDER)]:
        key = f"{'col' if column else 'row'}.n{width}.w{warps}"
        args = arguments(data, width, column)
        grid = (batch, triton.cdiv(n, width), 1)
        pair = {}
        for family in ("base", "promotion"):
            name = f"{family}.{key}"
            promote = family == "promotion"
            try:
                kernel = orgqr.orgqr_kernel.warmup(*args, grid=grid, num_warps=warps,
                                                   enable_drf_promotion=promote, enable_drf_licm=False,
                                                   dense_pipeline_stages=0, contract_pipeline_stages=0)
                kernel._init_handles()
            except OutOfResources as exc:
                report["failures"].append(dict(variant=name, reason=str(exc)))
                break
            common.retain(output, report, name, kernel)
            ttir, ir = kernel.asm["ttir"], kernel.asm["ttgir"]
            assert kernel.metadata.enable_drf_promotion == promote and not kernel.metadata.enable_drf_licm
            assert "tt.experimental_" not in str(kernel.src.attrs)
            report["code"][name] = dict(**common.resources(kernel), grid=grid, width=width, warps=warps,
                                        strides=args[2].stride(), ttgir=trace(ir), hash=kernel.hash,
                                        ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                                        ttgir_sha256=hashlib.sha256(ir.encode()).hexdigest())
            if promote:
                assert ttir == pair["base"].asm["ttir"], name
                facts = report["code"][name]["ttgir"]
                assert facts["grid_y_queries"] and facts["has_store_free_carried_loop"], (name, facts)
                assert [(x["loads"], x["stores"]) for x in facts["loops"]] == [(2, 0), (3, 1)], (name, facts)
                # The current guard conservatively requires the stride to
                # cover a full tile, even when only some elements are active.
                report["code"][name]["guard_passes"] = grid[1] > 1 and (
                    args[2].stride(2) >= args[-2] if column else args[2].stride(1) >= width)
                report["code"][name]["same_cubin_as_base"] = kernel.asm["cubin"] == pair["base"].asm["cubin"]
            elif (width, warps) == PROVIDER:
                default = orgqr.orgqr_kernel.warmup(*args, grid=grid)
                assert default.asm["cubin"] == kernel.asm["cubin"], name
            pair[family] = kernel
        if len(pair) == 2:
            builds[key] = (pair, grid, width, column, tuple(map(_signature, args)))
    assert "row.n32.w4" in builds and "col.n32.w4" in builds, report["failures"]
    return builds


def trial(report, builds, data, seed, names=None):
    inp, tau, storage, reference = data
    originals = inp.clone(), tau.clone()
    calls, checks = {}, {}

    def check_storage(name):
        assert (storage[:128] == GUARD).all() and (storage[-128:] == GUARD).all(), name
        for value, original in zip((inp, tau), originals):
            assert torch.equal(value.view(torch.uint8), original.view(torch.uint8)), name

    for key, (pair, grid, width, column, signature) in builds.items():
        args = arguments(data, width, column)
        assert tuple(map(_signature, args)) == signature
        out = args[2]
        for family, kernel in pair.items():
            name = f"{family}.{key}"
            out.fill_(float("nan"))
            run = kernel[grid]
            run(*args)
            check_storage(name)
            actual = out.double()
            torch.testing.assert_close(actual, reference, atol=ATOL, rtol=RTOL, msg=lambda msg: f"{name} {msg}")
            if family == "base":
                baseline = out.contiguous().clone()
            assert torch.equal(out.contiguous().view(torch.uint8), baseline.view(torch.uint8)), (name, seed)
            checks[name] = dict(max_error=(actual - reference).abs().max().item(), bitwise_vs_same_launch=True,
                                guards=True, inputs_unchanged=True)
            if not column and (names is None or name in names):
                calls[name] = lambda launch=run, values=args: launch(*values)
    assert names is None or set(calls) == set(names)
    rounds = SCREEN_ROUNDS if names is None else CONFIRM_ROUNDS
    timing = common.measure(calls, REPEATS, rounds, seed + 1)
    check_storage("graph replay")
    torch.testing.assert_close(storage[128:-128].view_as(inp).double(), reference, atol=ATOL, rtol=RTOL)
    return dict(seed=seed, validation=checks, timing=timing)


def study(shape, output):
    case_id = "orgqr_" + "x".join(map(str, shape))
    report = dict(id=case_id, shape=shape, code={}, failures=[], confirmations=[])
    try:
        data = prepare(shape, SCREEN)
        builds = compile_case(report, data, output)
        report["screen"] = trial(report, builds, data, SCREEN)
        medians = report["screen"]["timing"]["median_us"]
        best = {f: min((k for k in medians if k.startswith(f + ".")), key=medians.get) for f in ("base", "promotion")}
        base, promoted = best["base"], best["promotion"]
        pairs = dict(provider=("base.row.n32.w4", "promotion.row.n32.w4"), tuned=(base, promoted),
                     at_baseline_choice=(base, base.replace("base.", "promotion.")),
                     at_promoted_choice=(promoted.replace("promotion.", "base."), promoted))
        report.update(selection=best, pairs=pairs)
        names = sorted({name for pair in pairs.values() for name in pair})
        print(case_id, best, flush=True)
        for seed in FRESH:
            run = trial(report, builds, prepare(shape, seed), seed, names)
            samples = run["timing"]["samples_us"]
            run["speedups"] = {k: median(x / y for x, y in zip(samples[a], samples[b])) for k, (a, b) in pairs.items()}
            report["confirmations"].append(run)
            print(case_id, seed, run["speedups"], flush=True)
    except Exception as exc:
        report["failures"].append(dict(error=type(exc).__name__, reason=str(exc)))
        raise
    finally:
        common.write(output / f"{case_id}.json", report)
    runs = report["confirmations"]
    speeds = {k: [r["speedups"][k] for r in runs] for k in pairs}
    return dict(id=case_id, shape=shape, selection=best, pairs=pairs, paired_speedups=speeds,
                median_speedup={k: median(v) for k, v in speeds.items()},
                median_us={k: median(r["timing"]["median_us"][k] for r in runs) for k in names},
                evidence={k: report["code"][k] for k in names}, failures=report["failures"],
                validation_count=sum(len(r["validation"]) for r in [report["screen"], *runs]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    output = parser.parse_args().output
    torch.set_num_threads(4)
    source = Path(orgqr.__file__)
    pin = json.loads(source.with_name("provenance.json").read_text())
    assert common.sha(source) == pin["local_sha256"]
    assert common.sha(source.parent / pin["license_path"]) == pin["license_sha256"]
    compiler = common.sha(native.__file__)
    output.mkdir(parents=True, exist_ok=False)
    common.write(output / "environment.json", dict(
        gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(), cuda=torch.version.cuda,
        torch=torch.__version__, triton=triton.__version__, compiler_sha256=compiler, source=pin,
        driver_sha256=common.sha(__file__), common_sha256=common.sha(common.__file__), shapes=SHAPES,
        block_n_and_warps=CONFIGS, provider=PROVIDER, screen_seed=SCREEN, confirmation_seeds=FRESH,
        screen_rounds=SCREEN_ROUNDS, confirmation_rounds=CONFIRM_ROUNDS, graph_repeats=REPEATS,
        oracle="CPU FP64 torch.linalg.householder_product using stored FP32 torch.geqrf factors.",
        atol=ATOL, rtol=RTOL, output="Row-major timing. Column-major validation at provider launch.",
        selection="Independent minimum median launch per family frozen before confirmation.",
        timing="Shuffled CUDA graphs. Median paired baseline/promotion ratios per seed, then median across seeds."))
    records = [study(shape, output) for shape in SHAPES]
    assert compiler == common.sha(native.__file__)
    common.write(output / "summary.json", dict(compiler_sha256=compiler, records=records))


if __name__ == "__main__":
    main()
