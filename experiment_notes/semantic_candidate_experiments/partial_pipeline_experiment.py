#!/usr/bin/env python3
"""Measure selective prefetch on the pinned FlagGems triangular panel solve.

    python partial_pipeline_experiment.py --output /tmp/panel
    python partial_pipeline_experiment.py --shared-body-study --output /tmp/panel-shared
    python partial_pipeline_experiment.py --output /tmp/pilot --case f32_n128_k8 --warps 4 --screen-only --baseline-only

Time both branches of the real two-dimensional launch. K solve programs per
batch share A. Additional copy programs read ORIGINAL and write COEFFICIENT.
A single solve program has no peer, even though grid.y exceeds one. All timed
cases use non-unit diagonals and the provider's column-major output layouts.
Screen the default, unrestricted prefetch and a third prefetch variant. The
third uses a two-register budget by default. --shared-body-study selects a
single guarded loop body with unrestricted prefetch instead. Freeze each
family's launch and the overall winner before confirmation.
Exclude allocation, compilation, validation, host dispatch and launch selection.
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
import triton._C.libtriton as native
from triton.experimental.semantic_contracts.native import _signature
from triton.runtime.errors import OutOfResources

import cross_kernel_pipeline_experiment as common
from vendor.partial_pipeline import triangular_solve as source

# dtype, matrix order, number of solve programs per batch, upper triangle
CASES = {
    "f32_n128_k8": (torch.float32, 128, 8, False),
    "f32_n95_k8": (torch.float32, 95, 8, True),
    "f64_n128_k8": (torch.float64, 128, 8, False),
    "f32_n128_k1": (torch.float32, 128, 1, False),
    "f32_n128_k2": (torch.float32, 128, 2, False),
    "f64_n95_k2": (torch.float64, 95, 2, True),
}
DEFAULT_CASES = tuple(CASES)
FAMILIES = {
    "base": {},
    "prefetch": {"enable_drf_prefetch": True},
    "bounded": {"enable_drf_prefetch": True, "drf_prefetch_max_regs": 2},
}
BATCH, PROVIDER = 256, 4
SCREEN, FRESH = 20353, (31513, 42701, 53917)
REPEATS, SCREEN_ROUNDS, CONFIRM_ROUNDS = 8, 7, 13
TOL = {torch.float32: (3e-6, 2e-5), torch.float64: (2e-13, 2e-12)}
GUARD = -123.25


def study_families(shared_body=False, baseline_only=False):
    if baseline_only:
        return {"base": FAMILIES["base"]}
    if shared_body:
        return {"base": FAMILIES["base"], "prefetch": FAMILIES["prefetch"],
                "shared": dict(FAMILIES["prefetch"], drf_prefetch_shared_body=True)}
    return FAMILIES


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def text_bytes(cubin):
    """Size of this kernel's ELF text section, excluding metadata and debug info."""
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin)
        f.flush()
        sections = subprocess.run(["readelf", "-SW", f.name], capture_output=True, text=True, check=True).stdout
    name = " .text._panel_solve_kernel "
    section, = (line.split(name)[1] for line in sections.splitlines() if name in line)
    return int(section.split()[3], 16)


def prepare(case, seed):
    dtype, n, k, upper = CASES[case]
    generator = torch.Generator().manual_seed(seed)
    # Retain independent nonzero values in the triangle unused by the solve.
    a = torch.randn((BATCH, n, n), dtype=dtype, generator=generator) * (0.2 / n**0.5)
    a.diagonal(dim1=-2, dim2=-1).uniform_(1.25, 2.0, generator=generator)
    b = torch.randn((BATCH, n, k), dtype=dtype, generator=generator)
    ref = torch.linalg.solve_triangular(a.double(), b.double(), upper=upper)
    outputs = [torch.full((BATCH * n * cols + 256,), GUARD, device="cuda", dtype=dtype) for cols in (k, n)]
    x, coefficient = [buf[128:-128].view(BATCH, cols, n).mT for buf, cols in zip(outputs, (k, n))]
    return a.cuda(), b.cuda(), x, coefficient, outputs, ref.cuda()


def arguments(case, data):
    dtype, n, k, upper = CASES[case]
    a, b, x, coefficient = data[:4]
    batch = tuple(b.shape[:-2])
    # Match _solve_dense lines 758–794. Explicit wrapping preserves .value
    # in the pinned kernel on revisions which normalize Python tuples.
    panel = min(16 if dtype == torch.float64 else 32, triton.next_power_of_2(n))
    width = k + triton.cdiv(n, 32)**2
    assert n <= 128 and width <= 65535 and x.stride() == (n * k, 1, n)
    assert coefficient.stride() == (n * n, 1, n)
    args = (a, b, x, coefficient, a, tuple(coefficient.stride()), tuple(a.stride()), n, k, batch,
            tuple(a.stride()), tuple(b.stride()), upper, False, triton.next_power_of_2(n), panel, True, False)
    signature = (tuple(map(_signature, args[:5])), args[5:])
    return tuple(tl.constexpr(v) if isinstance(v, tuple) else v for v in args), (BATCH, width, 1), signature


def conditional_loads(lines, load_lines):
    """Map printed scf.if result names to reads yielded from either branch."""
    branches, results = {}, {}
    for i, line in enumerate(lines):
        op = line.lstrip()
        indent = len(line) - len(op)
        if " = scf.if " in op:
            branches[indent + 2] = (i + 1, op.split(" =", 1)[0].partition(":"))
        elif op.startswith("}") and not op.startswith("} else"):
            branches.pop(indent + 2, None)
        elif op.startswith("scf.yield ") and indent in branches:
            site, (name, _, arity) = branches[indent]
            for index, arg in enumerate(op.removeprefix("scf.yield ").split(" :", 1)[0].split(", ")):
                if arg in load_lines and site < load_lines[arg] < i + 1:
                    result = f"{name}#{index}" if arity else name
                    results[result] = (site, arg)
    return results


def trace(ir):
    lines, loops, covered = ir.splitlines(), [], set()
    # Count loop-carried initial values defined by actual prologue loads.
    # The coefficient copy also loads outside the loop, but is never carried.
    load_lines = {line.split(" = tt.load ", 1)[0].strip(): i + 1
                  for i, line in enumerate(lines) if " = tt.load " in line}
    guarded = conditional_loads(lines, load_lines)
    for i, line in enumerate(lines):
        if "scf.for " not in line:
            continue
        indent = len(line) - len(line.lstrip())
        end = next(j for j in range(i + 1, len(lines)) if lines[j].startswith(" " * indent + "}"))
        covered.update(range(i, end + 1))
        body = "\n".join(lines[i+1:end])
        bindings = line.partition("iter_args(")[2].partition(")")[0]
        initial = [binding.partition("=")[2].strip() for binding in bindings.split(",") if binding]
        carried = {value: load_lines[value] for value in initial if value in load_lines}
        carried.update({guarded[v][1]: load_lines[guarded[v][1]] for v in initial if v in guarded})
        loops.append(dict(line=i+1, loads=body.count("tt.load "), stores=body.count("tt.store "),
                          iter_args="iter_args(" in line, barriers=body.count("ttg.barrier"),
                          carried_loads=len(carried), prologue_loads=carried,
                          conditional_prologue=[guarded[value][0] for value in initial if value in guarded],
                          conditional_reads=[(site, load_lines[v]) for site, v in guarded.values() if i + 1 < site < end],
                          async_copies=body.count("ttg.async_copy_global_to_local")))
    return dict(loops=loops, total_loads=ir.count("tt.load "), total_stores=ir.count("tt.store "),
                carried_loads=sum(loop["carried_loads"] for loop in loops),
                barriers=ir.count("ttg.barrier"), ifs=ir.count("scf.if "),
                grid_y_queries=ir.count("tt.get_num_programs y"),
                load_lines_outside_loops=[j + 1 for j, line in enumerate(lines)
                                          if j not in covered and "tt.load " in line],
                memory_lines=[j + 1 for j, line in enumerate(lines)
                              if any(op in line for op in ("tt.load ", "tt.store ", "ttg.barrier",
                                                          "ttg.async_copy_global_to_local"))])


def compile_case(report, data, options):
    args, grid, signature = arguments(report["id"], data)
    families = study_families(options.shared_body_study, options.baseline_only)
    builds = {}
    for warps in options.warps:
        group = {}
        for family, kwargs in families.items():
            name = f"{family}.w{warps}"
            print(report["id"], "compiling", name, flush=True)
            try:
                kernel = source._panel_solve_kernel.warmup(*args, grid=grid, num_warps=warps, **kwargs)
                kernel._init_handles()
            except OutOfResources as exc:
                report["failures"].append(dict(name=name, reason=str(exc)))
                break
            assert getattr(kernel.metadata, "enable_drf_prefetch", False) == (family != "base")
            shared_body = getattr(kernel.metadata, "drf_prefetch_shared_body", False)
            assert shared_body == (family == "shared"), name
            budget = getattr(kernel.metadata, "drf_prefetch_max_regs", None)
            if family == "bounded":
                assert budget == kwargs["drf_prefetch_max_regs"], name
            elif shared_body:
                assert budget == 0, name
            assert "tt.experimental_" not in str(kernel.src.attrs)
            common.retain(options.output, report, name, kernel)
            ttir, ir = kernel.asm["ttir"], kernel.asm["ttgir"]
            record = dict(**common.resources(kernel), warps=warps, grid=grid, hash=kernel.hash,
                          drf_prefetch_max_regs=budget, drf_prefetch_shared_body=shared_body,
                          ttir_sha256=digest(ttir), ttgir_sha256=digest(ir), ttgir=trace(ir),
                          ptx_bar_sync=kernel.asm["ptx"].count("bar.sync"))
            if options.shared_body_study:
                record["text_bytes"] = text_bytes(kernel.asm["cubin"])
            if family != "base":
                base = group[f"base.w{warps}"]
                assert ttir == base.asm["ttir"], name
                record.update(same_cubin_as_base=kernel.asm["cubin"] == base.asm["cubin"],
                              same_ttgir_as_base=ir == base.asm["ttgir"])
                facts = record["ttgir"]
                if report["shape"][-1] == 1:
                    assert record["same_ttgir_as_base"] and record["same_cubin_as_base"], name
                    assert facts["carried_loads"] == 0, name
                elif family != "bounded" or facts["carried_loads"]:
                    expected = [(True, 1, 1)] if shared_body else [(True, 1, 1), (False, 1, 1)]
                    assert facts["grid_y_queries"] == 1 and facts["barriers"] == len(expected), name
                    assert [(v["iter_args"], v["stores"], v["barriers"]) for v in facts["loops"]] == expected, name
                    if family != "bounded":
                        assert facts["carried_loads"] == 2, name
                    assert len(facts["load_lines_outside_loops"]) == 1 + facts["carried_loads"], name
                    loop = facts["loops"][0]
                    if shared_body:
                        assert len(loop["conditional_prologue"]) == 2, name
                        # Two lookahead reads and two load-site fallbacks share one loop.
                        assert len(loop["conditional_reads"]) == 4, name
                    else:
                        assert loop["loads"] == facts["loops"][1]["loads"], name
                print(name, record["ttgir"], flush=True)
            report["code"][name] = record
            group[name] = kernel
        if len(group) == len(families):
            builds.update(group)
    assert builds and (PROVIDER not in options.warps or f"base.w{PROVIDER}" in builds), report["failures"]
    return builds, grid, signature


def singleton_alias(builds, args, grid):
    """Same binary, grid.x reduced to one. Copy programs have independent inputs.

    X starts 32 elements into the last row of A and extends 32 elements past
    its end. The first 95 solution entries are zero. X[95]=2 overwrites the
    last diagonal before the final panel computes X[127]=6/2. Prefetching
    that diagonal from an earlier iteration could incorrectly produce 6.
    """
    n = 128
    guard = torch.full((n*n + 32 + 256,), GUARD, device="cuda", dtype=torch.float32)
    a = guard[128:128+n*n].view(1, n, n)
    x = guard[128+n*n-n+32:-128].view(1, 1, n).mT
    original = torch.eye(n, device="cuda").unsqueeze(0)
    coefficient = torch.empty_like(original).mT
    b = torch.zeros_like(x, memory_format=torch.contiguous_format)
    b[0, 95, 0], b[0, 127, 0] = 2., 6.
    expected = b.clone()
    expected[0, -1, 0] = 3.
    test_args = (a, b, x, coefficient, original, *args[5:])
    assert all(t.data_ptr() % 16 == 0 for t in test_args[:5])
    alias_grid = (1, grid[1], 1)
    checks = {}
    for name, kernel in builds.items():
        guard.fill_(GUARD)
        a.copy_(original)
        coefficient.fill_(float("nan"))
        kernel[alias_grid](*test_args)
        assert torch.equal(coefficient, original) and torch.equal(x, expected), (name, x[0, -1])
        assert (guard[:128] == GUARD).all() and (guard[-128:] == GUARD).all()
        checks[name] = dict(grid=alias_grid, last=float(x[0, -1, 0]), exact=True)
    return checks


def trial(case, compiled, data, seed, names=None):
    builds, grid, signature = compiled
    args, actual_grid, actual_signature = arguments(case, data)
    assert actual_signature == signature and actual_grid == grid
    a, b, x, coefficient, storage, reference = data
    originals = a.clone(), b.clone()
    calls, checks, baselines = {}, {}, {}
    atol, rtol = TOL[a.dtype]

    def validate():
        for buf in storage:
            assert (buf[:128] == GUARD).all() and (buf[-128:] == GUARD).all()
        for actual, expected in ((a, originals[0]), (b, originals[1]), (coefficient.contiguous(), originals[0])):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        torch.testing.assert_close(x.double(), reference, atol=atol, rtol=rtol)

    for name, kernel in builds.items():
        x.fill_(float("nan"))
        coefficient.fill_(float("nan"))
        launch = kernel[grid]
        launch(*args)
        validate()
        family, warps = name.split(".")
        if family == "base":
            baselines[warps] = x.mT.contiguous().clone()
        assert torch.equal(x.mT.contiguous().view(torch.uint8), baselines[warps].view(torch.uint8)), name
        checks[name] = dict(max_error=float((x.double() - reference).abs().max()), bitwise_vs_same_launch=True,
                            coefficient_bitwise=True, guards=True, inputs_unchanged=True)
        if names is None or name in names:
            calls[name] = lambda run=launch: run(*args)
    assert names is None or set(calls) == set(names)
    timing = common.measure(calls, REPEATS, SCREEN_ROUNDS if names is None else CONFIRM_ROUNDS, seed + 1)
    validate()
    return dict(seed=seed, timing=timing, validation=checks)


def select(times):
    """Freeze family choices first. Give the stock kernel priority on exact ties."""
    families = study_families(shared_body=any(x.startswith("shared.") for x in times))
    best = {f: min((x for x in times if x.startswith(f + ".")), key=times.get)
            for f in families if any(x.startswith(f + ".") for x in times)}
    pairs = {}
    if "prefetch" in best:
        base, candidate = best["base"], best["prefetch"]
        third = "shared" if "shared" in best else "bounded"
        best["joint"] = min(best.values(), key=times.get)
        pairs.update(tuned=(base, candidate), at_baseline_choice=(base, base.replace("base.", "prefetch.")),
                     at_prefetch_choice=(candidate.replace("prefetch.", "base."), candidate))
        pairs[f"{third}_tuned"] = (base, best[third])
        pairs["joint"] = (base, best["joint"])
        if f"base.w{PROVIDER}" in times:
            pairs["provider"] = (f"base.w{PROVIDER}", f"prefetch.w{PROVIDER}")
            pairs[f"{third}_provider"] = (f"base.w{PROVIDER}", f"{third}.w{PROVIDER}")
    return best, pairs


def study(case, options):
    data = prepare(case, SCREEN)
    args, grid, _ = arguments(case, data)
    dtype, n, k, upper = CASES[case]
    report = dict(id=case, shape=(BATCH, n, k), dtype=dtype, upper=upper, unit=False, copy=True, flat=False,
                  panel=args[15], strides=[v.stride() for v in args[:5]], grid=grid, code={}, failures=[], confirmations=[])
    try:
        compiled = compile_case(report, data, options)
        if case == "f32_n128_k1":
            report["alias_negative"] = singleton_alias(compiled[0], args, grid)
        report["screen"] = trial(case, compiled, data, SCREEN)
        times = report["screen"]["timing"]["median_us"]
        best, pairs = select(times)
        report["selection"] = best
        print(case, best, times, flush=True)
        report["pairs"] = pairs
        names = sorted({x for pair in pairs.values() for x in pair})
        if pairs and not options.screen_only:
            for seed in FRESH:
                run = trial(case, compiled, prepare(case, seed), seed, names)
                samples = run["timing"]["samples_us"]
                run["speedups"] = {key: 1.0 if a == b else median(x/y for x, y in zip(samples[a], samples[b]))
                                    for key, (a, b) in pairs.items()}
                report["confirmations"].append(run)
                print(case, seed, run["speedups"], flush=True)
    except Exception as exc:
        report["failures"].append(dict(error=type(exc).__name__, reason=str(exc)))
        raise
    finally:
        common.write(options.output / f"{case}.json", report)
    runs = report["confirmations"]
    speeds = {key: [r["speedups"][key] for r in runs] for key in pairs} if runs else {}
    return dict(id=case, selection=best, pairs=pairs, screen_us=times, paired_speedups=speeds,
                median_speedup={key: median(v) for key, v in speeds.items()},
                median_us={key: median(r["timing"]["median_us"][key] for r in runs) for key in names} if runs else {},
                evidence={key: report["code"][key] for key in names or times}, failures=report["failures"],
                alias_negative=report.get("alias_negative"),
                validation_count=sum(len(r["validation"]) for r in [report["screen"], *runs]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", nargs="+", choices=CASES, default=DEFAULT_CASES)
    parser.add_argument("--warps", nargs="+", type=int, choices=(1, 2, 4, 8), default=(1, 2, 4, 8))
    parser.add_argument("--baseline-only", action="store_true", help="Compile and screen only the stock kernel")
    parser.add_argument("--screen-only", action="store_true", help="Skip the three fresh confirmation seeds")
    parser.add_argument("--shared-body-study", action="store_true",
                        help="Compare the default and unrestricted prefetch with shared-loop prefetch")
    options = parser.parse_args()
    torch.set_num_threads(4)
    output = options.output
    output.mkdir(parents=True, exist_ok=False)
    folder = Path(source.__file__).parent
    pin = json.loads((folder / "provenance.json").read_text())
    assert common.sha(source.__file__) == pin["local_sha256"]
    assert common.sha(folder / pin["license_path"]) == pin["license_sha256"]
    body = Path(source.__file__).read_text().split("@triton.jit", 1)[1]
    assert digest("@triton.jit" + body) == pin["upstream_lines_253_419_sha256"]
    compiler = common.sha(native.__file__)
    common.write(output / "environment.json", dict(
        gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(), cuda=torch.version.cuda,
        torch=torch.__version__, triton=triton.__version__, compiler_sha256=compiler, source=pin,
        driver_sha256=common.sha(__file__), common_sha256=common.sha(common.__file__), cases=options.case,
        families=study_families(options.shared_body_study, options.baseline_only),
        shared_body_study=options.shared_body_study,
        baseline_only=options.baseline_only, screen_only=options.screen_only, warps=options.warps, provider=PROVIDER,
        screen_seed=SCREEN, confirmation_seeds=FRESH, graph_repeats=REPEATS, screen_rounds=SCREEN_ROUNDS,
        confirmation_rounds=CONFIRM_ROUNDS, tolerances={str(k): v for k, v in TOL.items()},
        oracle="CPU FP64 torch.linalg.solve_triangular on actual inputs, plus exact coefficient copy and guard checks.",
        timing="Shuffled graph timings on identical buffers, including coefficient copy and solution. "
               "Minimize screen medians per family and jointly across all families including base. "
               "Freeze before taking median paired baseline/candidate per fresh seed and median over seeds. "
               "When joint selects the baseline, use the same measurement and report 1.0."))
    records = [study(case, options) for case in options.case]
    assert compiler == common.sha(native.__file__)
    common.write(output / "summary.json", dict(compiler_sha256=compiler, records=records))


if __name__ == "__main__":
    main()
