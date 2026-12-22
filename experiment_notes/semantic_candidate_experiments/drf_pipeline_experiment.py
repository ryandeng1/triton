#!/usr/bin/env python3
"""Compare inferred and explicit pipeline legality on unchanged FlagGems rotary.

Run from a local Triton CUDA build with an unused directory::

    python experiment_notes/semantic_candidate_experiments/drf_pipeline_experiment.py --output /tmp/drf-rope

The device measurements include both Q and K loops and all generated guards.
They exclude compiler, launch tuning, allocation, Python dispatch and validation.
"""

import argparse
import copy
import hashlib
from pathlib import Path
import statistics

import cross_kernel_flaggems_adapters as adapter
import cross_kernel_pipeline_experiment as common

# Same fixed launches as the earlier pipeline profitability study. Both
# fixed comparisons use four stages. Independent tuning also tries two and three.
FIXED_WARPS = {"fg_rotary_t128_q32_k8_d128_f32": 2, "fg_rotary_t1024_q32_k8_d128_bf16": 1}
SCREEN_SEED = 61703
TEST_SEEDS = (72719, 82721, 92723)
DEPTHS = (2, 3, 4)
REPETITIONS = 32


def compile_case(case, data, output):
    import triton
    from triton.compiler import ASTSource
    from triton.experimental.semantic_contracts.native import _signature

    kernels, evidence = {}, {}
    for config in adapter.configurations(case):
        spec = adapter.launch_spec(case, data, config)
        args, groups = spec["args"], spec["groups"]
        common.allocation_contract(args, groups)
        signature = tuple(map(_signature, args))
        grid = (*spec["grid"], 1, 1)
        options = dict(spec["options"], **common.BASE_OPTIONS, enable_drf_licm=False, dense_pipeline_stages=0)
        baseline = spec["fn"].warmup(*args, grid=grid, **options)
        # Check that varying the ordinary launch depth does not add more
        # distinct baselines for this kernel. Search all four warp counts.
        for depth in DEPTHS:
            plain = spec["fn"].warmup(*args, grid=grid, **dict(options, num_stages=depth))
            assert plain.asm["cubin"] == baseline.asm["cubin"]
        assert "tt.experimental_" not in str(baseline.src.attrs)
        oracle_attrs = copy.deepcopy(baseline.src.attrs)
        for i, group in groups.items():
            oracle_attrs.setdefault((i,), []).append(("tt.experimental_alias_group", group))
        variants = {"base": baseline}
        for depth in (0, *DEPTHS):
            source = ASTSource(baseline.src.fn, baseline.src.signature,
                               constexprs=baseline.src.constants, attrs=copy.deepcopy(oracle_attrs))
            variants[f"alias{depth}"] = triton.compile(
                source, target=baseline.metadata.target, options=dict(options, contract_pipeline_stages=depth))
            if depth:
                for guard in ("drf", "interval"):
                    variants[f"{guard}{depth}"] = spec["fn"].warmup(
                        *args, grid=grid, **dict(options, dense_pipeline_stages=depth, dense_pipeline_guard=guard))
        for variant, kernel in variants.items():
            name = f"{variant}.w{config['warps']}"
            kernel._init_handles()
            common.retain(output, case, name, kernel)
            ttir, ttgir = kernel.asm["ttir"], kernel.asm["ttgir"]
            assert ("tt.experimental_alias_group" in ttir) == variant.startswith("alias")
            if not variant.startswith("alias"):
                assert ttir == baseline.asm["ttir"], name
            dense = variant.startswith(("drf", "interval"))
            assert kernel.metadata.dense_pipeline_stages == (int(variant[-1]) if dense else 0)
            if dense:
                assert kernel.metadata.dense_pipeline_guard == variant[:-1]
            assert "tt.experimental_dense_pipeline" not in ttgir
            assert kernel.metadata.contract_pipeline_stages == (int(variant[-1]) if variant.startswith("alias") else 0)
            kernels[name] = kernel
            evidence[name] = dict(
                **common.resources(kernel), guards=ttgir.count("scf.if "), else_regions=ttgir.count("} else {"),
                ttgir_sha256=hashlib.sha256(ttgir.encode()).hexdigest(),
                ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                same_cubin_as_base=kernel.asm["cubin"] == baseline.asm["cubin"])
        assert not evidence[f"base.w{config['warps']}"]["async_copies"]
    # Some warp counts may yield no async copies. Require a guarded transform at
    # the historical fixed configuration, and record every inactive candidate.
    for guard in ("drf", "interval"):
        fixed = evidence[f"{guard}4.w{FIXED_WARPS[case['id']]}"]
        assert fixed["guards"] == fixed["else_regions"] == 2 and fixed["async_copies"], (case["id"], fixed)
    return kernels, evidence, grid, signature


def validate(case, data, kernels, grid, signature):
    import torch
    from triton.experimental.semantic_contracts.native import _signature

    # All configurations differ only in compiler options. Reuse the exact
    # same arguments and allocations throughout each paired measurement.
    spec = adapter.launch_spec(case, data, {"warps": 1})
    args = spec["args"]
    common.allocation_contract(args, spec["groups"])
    assert (*spec["grid"], 1, 1) == grid and tuple(map(_signature, args)) == signature
    calls = {name: (lambda run=k[grid]: run(*args)) for name, k in kernels.items()}
    references, checks = {}, {}
    for name, call in calls.items():
        adapter.reset(case, data)
        call()
        oracle = adapter.validate(case, data)
        outputs = adapter.output_tensors(data)
        mode, warps = name.split(".")
        if mode == "base":
            references[warps] = {key: tensor.clone() for key, tensor in outputs.items()}
        exact = {key: bool(torch.equal(tensor.view(torch.uint8), references[warps][key].view(torch.uint8)))
                 for key, tensor in outputs.items()}
        assert all(exact.values()), (case["id"], name, exact)
        checks[name] = dict(oracle=oracle, bitwise_vs_matching_baseline=exact)
    return calls, checks


def comparisons(best, fixed):
    """Make every comparison from the frozen calibration, before confirmation."""
    drf = best["drf"]
    return {
        "drf_vs_tuned_baseline": (best["base"], drf),
        "interval_vs_tuned_baseline": (best["base"], best["interval"]),
        "drf_vs_tuned_interval": (best["interval"], drf),
        "drf_vs_interval_same_schedule": (drf.replace("drf", "interval"), drf),
        "alias_vs_tuned_baseline": (best["base"], best["alias"]),
        "drf_vs_tuned_alias": (best["alias"], drf),
        "drf_vs_alias_same_schedule": (drf.replace("drf", "alias"), drf),
        "drf_vs_base_same_warps": ("base." + drf.split(".")[1], drf),
        "fixed_drf_vs_baseline": (f"base.w{fixed}", f"drf4.w{fixed}"),
        "fixed_interval_vs_baseline": (f"base.w{fixed}", f"interval4.w{fixed}"),
        "fixed_alias_vs_baseline": (f"base.w{fixed}", f"alias4.w{fixed}"),
        "fixed_alias_only_vs_baseline": (f"base.w{fixed}", f"alias0.w{fixed}"),
    }


def study(case, output):
    data = adapter.prepare(case, SCREEN_SEED)
    kernels, evidence, grid, signature = compile_case(case, data, output)
    calls, checks = validate(case, data, kernels, grid, signature)
    timing = common.measure(calls, REPETITIONS, 9, SCREEN_SEED + 1)
    medians = timing["median_us"]
    best = {family: min((k for k in calls if k.startswith(family) and not k.startswith("alias0")),
                        key=medians.get) for family in ("base", "drf", "interval", "alias")}
    pairs = comparisons(best, FIXED_WARPS[case["id"]])
    names = sorted({name for pair in pairs.values() for name in pair})
    report = dict(case=case, resources=evidence, screen=dict(seed=SCREEN_SEED, validation=checks, timing=timing),
                  selection=best, pairs=pairs, confirmations=[])
    print(case["id"], best, flush=True)
    for seed in TEST_SEEDS:
        data = adapter.prepare(case, seed)
        calls, checks = validate(case, data, kernels, grid, signature)
        timing = common.measure({name: calls[name] for name in names}, REPETITIONS, 15, seed + 1)
        adapter.validate(case, data)
        samples = timing["samples_us"]
        ratios = {key: statistics.median(a / b for a, b in zip(samples[base], samples[candidate]))
                  for key, (base, candidate) in pairs.items()}
        report["confirmations"].append(dict(seed=seed, timing=timing, validation=checks, speedups=ratios))
    common.write(output / f"{case['id']}.json", report)
    confirmations = report["confirmations"]
    speeds = {k: [r["speedups"][k] for r in confirmations] for k in pairs}
    times = {k: statistics.median(r["timing"]["median_us"][k] for r in confirmations) for k in names}
    print(case["id"], "baseline / DRF", speeds["drf_vs_tuned_baseline"], flush=True)
    return dict(case=case["id"], selection=best, comparisons=pairs, paired_speedups=speeds,
                median_speedup={k: statistics.median(v) for k, v in speeds.items()}, median_us=times,
                evidence={k: evidence[k] for k in names}, validation_count=len(kernels) * (1 + len(TEST_SEEDS)))


def coverage_controls(output):
    """Check negative cases with the same build and no extra memory contracts."""
    import triton
    import recurrent_licm_experiment as recurrent

    records = []
    for case in adapter.cases():
        if case["family"] != "rotary_embedding" or case["id"] in FIXED_WARPS:
            continue
        data = adapter.prepare(case, SCREEN_SEED)
        for config in adapter.configurations(case):
            spec = adapter.launch_spec(case, data, config)
            grid, args = (*spec["grid"], 1, 1), spec["args"]
            options = dict(spec["options"], **common.BASE_OPTIONS)
            original = spec["fn"].warmup(*args, grid=grid, **options)
            for guard in ("drf", "interval"):
                candidate = spec["fn"].warmup(*args, grid=grid, **options, dense_pipeline_stages=4,
                                               dense_pipeline_guard=guard)
                assert candidate.asm["cubin"] == original.asm["cubin"]
                adapter.reset(case, data)
                candidate[grid](*args)
                records.append(dict(case=case["id"], config=config, guard=guard, unchanged_cubin=True,
                                    validation=adapter.validate(case, data)))

    source = recurrent.ROOT / "results/recurrent_licm_final/kernels.py"
    fn = getattr(recurrent.load_module(source), recurrent.NAME)
    case = next(c for c in recurrent.CASES if c["id"] == "upstream500")
    data = recurrent.data(case, SCREEN_SEED)
    for bv, warps, stages in recurrent.CONFIGS:
        args = recurrent.arguments(case, data, bv)
        grid = (1, triton.cdiv(case["V"], bv), data["N"] * case["HV"])
        options = dict(num_warps=warps, num_stages=stages, **common.BASE_OPTIONS)
        kernels = {"base": fn.warmup(*args, grid=grid, **options)}
        for guard in ("drf", "interval"):
            kernels[guard] = fn.warmup(*args, grid=grid, **options, dense_pipeline_stages=4, dense_pipeline_guard=guard)
            assert kernels[guard].asm["cubin"] == kernels["base"].asm["cubin"]
        checks = recurrent.validate(case, data, dict(kernels=kernels, grid=grid, args=args))
        assert all(v["same_config_bitwise_equal_to_original"] for v in checks.values())
        records.append(dict(case=case["id"], config=[bv, warps, stages], unchanged_cubin=True, validation=checks))
    common.write(output / "coverage.json", dict(recurrent_source_sha256=common.sha(source), records=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    import torch
    import triton
    import triton._C.libtriton as libtriton

    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [c for c in adapter.cases() if c["id"] in FIXED_WARPS]
    assert len(cases) == len(FIXED_WARPS)
    native = common.sha(libtriton.__file__)
    common.write(args.output / "environment.json", dict(
        gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__, native_sha256=native,
        driver_sha256=common.sha(__file__), common_sha256=common.sha(common.__file__), provenance=adapter.provenance(),
        fixed_warps=FIXED_WARPS, screen_seed=SCREEN_SEED, confirmation_seeds=TEST_SEEDS, graph_repetitions=REPETITIONS,
        screen_rounds=9, confirmation_rounds=15, depths=DEPTHS, warp_counts=[1, 2, 4, 8],
        selection="Independently minimize median time for baseline, DRF, interval and alias pipelines. Alias depth 0 is a control.",
        ratio="Median of baseline / candidate times paired by shuffled round, then median over fresh seeds."))
    records = [study(case, args.output) for case in cases]
    coverage_controls(args.output)
    assert native == common.sha(libtriton.__file__), "Native compiler changed during experiment"
    common.write(args.output / "summary.json", dict(native_sha256=native, records=records))


if __name__ == "__main__":
    main()
