"""Measure manual source rewrites of the pinned FlagGems CTC inference kernel.

From this directory in a checkout with CUDA PyTorch and local Triton installed,
run `python ctc_forwarding_experiment.py --check` for correctness only. Use
`python ctc_forwarding_experiment.py --output /tmp/ctc.json` on an idle GPU
to screen warp counts and time the selected launches on fresh inputs.

The native forwarding pass stays disabled throughout. The alias-group control
uses the original source with checked allocation contracts. Other variants
manually hoist the label load, forward the previous row using gathers, defer
scratch stores, or combine those changes. Each program owns two scratch rows
and never reads another program's rows. Only the inference kernel is timed.
"""

import argparse
import ast
import copy
from hashlib import sha256
import linecache
from pathlib import Path
from statistics import median

import torch
import triton
import triton._C.libtriton as native
from triton.compiler import ASTSource
from triton.experimental.semantic_contracts.native import _signature

import cross_kernel_pipeline_experiment as common
from ctc_licm_experiment import REV as PIN, SOURCE_SHA as SHA

SOURCE = Path(__file__).resolve().parent / "results/ctc_licm_final/sources/ctc_loss.upstream.py"
ENTRY = "_ctc_loss_forward_full_length_reduce_kernel"
GROUPS = {0: 0, 1: 1, 2: 2, 3: 2, 4: 4, 5: 5}
OPTIONS = dict(
    common.BASE_OPTIONS,
    num_stages=3,
    enable_drf_forwarding=False,
    enable_drf_promotion=False,
    enable_drf_licm=False,
    enable_drf_prefetch=False,
)
SCREEN, SEEDS = 50601, (50611, 50613, 50617)
WARPS = (1, 2, 4)
REPS = 8
# T, N, C, maximum target length
CASES = (
    (64, 32, 64, 15),
    (128, 256, 64, 15),
    (128, 128, 64, 24),
    (256, 128, 64, 48),
    (256, 128, 128, 64),
)
EDGES = ((1, 4, 8, 1), (17, 8, 8, 0), (33, 16, 8, 15))


def kernels():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError(f"Unexpected FlagGems source digest at {SOURCE} for revision {PIN}")
    text = raw.decode("utf-8")
    source = {n.name: ast.get_source_segment(text, n) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    base = source[ENTRY]

    def replace(s, start, stop, repl):
        assert s.count(start) == 1 and s.count(stop) == 1
        i = s.index(start)
        j = s.index(stop, i)
        return s[:i] + repl + s[j:]

    # Preserve all stores and synchronization. The previous alpha vector has
    # -inf outside valid_state. Clamp before gather, then restore masked values.
    forward = replace(
        base,
        "        prev0 = tl.load",
        "        prev_target_index =",
        """
        prev0 = alpha
        prev1 = tl.where((states > 0) & stored_state,
                         tl.gather(alpha, tl.maximum(states - 1, 0), axis=0), -float("inf"))
        prev2 = tl.where((states > 1) & stored_state,
                         tl.gather(alpha, tl.maximum(states - 2, 0), axis=0), -float("inf"))
""",
    )
    # Sink the observable scratch stores, including the penultimate row. No
    # external memory access between these updates can read scratch. Keep the
    # original post-loop fence before the scalar final loads.
    sink = replace(
        forward,
        "    tl.store(scratch_batch",
        "    for t in tl.range",
        "    previous = tl.full((BLOCK_S,), 0.0, tl.float32)\n",
    )
    sink = replace(
        sink,
        "        tl.store(cur_base",
        "    if T <= 0:",
        """
        previous = prev0

    if T > 1:
        tl.store(scratch_batch + ((T - 2) % 2) * STATE_COUNT_MAX + states,
                 previous, mask=stored_state)
    tl.store(scratch_batch + ((T - 1) % 2) * STATE_COUNT_MAX + states,
             alpha, mask=stored_state)

""",
    )

    def hoist(s):
        # The launcher guarantees T>=1. Do not load previous labels for T=1.
        i, j = s.index("        prev_target_index ="), s.index("        acc =")
        body = "\n".join(line[4:] for line in s[i:j].splitlines()) + "\n"
        body = body.replace("mask=target_mask &", "mask=(T > 1) & target_mask &")
        s = s[:i] + s[j:]
        return s.replace("    for t in tl.range", body + "    for t in tl.range")

    changes = dict(hoist=hoist(base), forward=forward, sink=sink, both=hoist(sink))
    code = "import triton\nimport triton.language as tl\n_debug_barrier = tl.debug_barrier\n"
    for name in ("_logaddexp", "_logaddexp3", ENTRY):
        code += "\n@triton.jit\n" + source[name] + "\n"
    for name, body in changes.items():
        code += "\n@triton.jit\n" + body.replace(ENTRY, "ctc_" + name) + "\n"
    file = "<ctc-private-state>"
    linecache.cache[file] = (len(code), None, code.splitlines(True), file)
    env = {"__name__": "ctc_replay"}
    exec(compile(code, file, "exec"), env)
    fns = dict(base=env[ENTRY], alias=env[ENTRY])
    fns.update({n: env["ctc_" + n] for n in changes})
    return fns, sha256(code.encode()).hexdigest()


def arguments(case, seed):
    t, n, c, u = case
    s = 2 * u + 1
    assert t >= 1 and max(t * n * c, n * 2 * s) < 2**31
    gen = torch.Generator().manual_seed(seed)
    logp = torch.randn(t, n, c, generator=gen).log_softmax(-1)
    target = torch.randint(1, c, (n, u), generator=gen, dtype=torch.int32)
    for k in range(1, u, 3):
        target[:, k] = target[:, k - 1]
    lens = torch.randint(u // 2, u + 1, (n,), generator=gen)
    lens[0], lens[1], lens[-1] = 0, min(1, u), u
    loss, alpha = torch.ops.aten._ctc_loss.Tensor(
        logp.double(), target.long(), torch.full_like(lens, t), lens, 0, False
    )
    reference = loss / lens.clamp_min(1) / n
    inputs = (logp, target, lens)

    def buf(count):
        return torch.full((count + 128,), 17.0, device="cuda")[64:-64]

    x, y, z = (a.cuda() for a in inputs)
    args = (
        x,
        y,
        z,
        z,
        buf(n),
        buf(n * 2 * s).view(n, 2, s),
        t,
        n,
        c,
        u,
        s,
        0,
        False,
        1,
        triton.next_power_of_2(s),
    )
    assert common.allocation_contract(args, GROUPS)
    return args, inputs, reference, alpha


def build(fns, case, warps):
    args = arguments(case, SCREEN)[0]
    grid = (case[1], 1, 1)
    runs, evidence = {}, {}
    for w in warps:
        base = None
        for name, fn in fns.items():
            opts = dict(OPTIONS, num_warps=w)
            if name == "alias":
                assert base is not None
                attrs = copy.deepcopy(base.src.attrs)
                for i, g in GROUPS.items():
                    attrs.setdefault((i,), []).append(("tt.experimental_alias_group", g))
                src = ASTSource(fn, base.src.signature, constexprs=base.src.constants, attrs=attrs)
                opts.update(enable_contract_licm=True, enable_contract_load_reuse=True)
                k = triton.compile(src, target=base.metadata.target, options=opts)
            else:
                k = fn.warmup(*args, grid=grid, **opts)
                if name == "base":
                    base = k
            key = f"{name}.{w}"
            k._init_handles()
            ir, ptx = k.asm["ttgir"], k.asm["ptx"]
            assert ("tt.experimental_alias_group" in ir) == (name == "alias")
            loop = ir.partition("scf.for ")[2].partition("\n    }")[0]
            evidence[key] = dict(
                **common.resources(k),
                ttgir=sha256(ir.encode()).hexdigest(),
                loop_ld=loop.count("tt.load "),
                loop_st=loop.count("tt.store "),
                loop_gather=loop.count("tt.gather "),
                global_ld=ptx.count("ld.global"),
                global_st=ptx.count("st.global"),
                sync=ptx.count("bar.sync"),
            )
            runs[key] = k[grid]
    return runs, evidence, tuple(map(_signature, args))


def trial(case, builds, seed, rounds=0, names=None):
    args, inputs, ref, alpha = arguments(case, seed)
    t, n, c, u = case
    runs, _, sig = builds
    assert sig == tuple(map(_signature, args))
    calls, errors = {}, {}
    out, scratch = args[4:6]
    for key, run in runs.items():
        out.fill_(float("nan"))
        scratch.fill_(17.0)
        calls[key] = lambda run=run: run(*args)
        calls[key]()
        y, state = out.cpu(), scratch.cpu()
        torch.testing.assert_close(y.double(), ref, rtol=1e-5, atol=2e-6)
        for a in (out, scratch):
            assert bool((a._base[:64] == 17).all() and (a._base[-64:] == 17).all())
        if key.startswith("base."):
            expected = y, state
            valid = torch.arange(2 * u + 1) < 2 * inputs[2][:, None] + 1
            for step in range(max(t - 2, 0), t):
                torch.testing.assert_close(
                    state[:, step % 2][valid].double(),
                    alpha[:, step][valid],
                    rtol=1e-5,
                    atol=1e-5,
                )
            if t == 1:
                assert (state[:, 1] == 17.0).all()
        for got, want in zip((y, state), expected):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), key
        errors[key] = (y.double() - ref).abs().max().item()
    row = dict(seed=seed, max_abs=errors)
    if rounds:
        row["timing"] = common.measure({k: calls[k] for k in names}, REPS, rounds, seed + 1)
        assert torch.equal(out.cpu(), expected[0]) and torch.equal(scratch.cpu(), expected[1])
    assert all(torch.equal(x.cpu(), src) for x, src in zip(args[:3], inputs, strict=True))
    return row


def study(case, fns, check):
    builds = build(fns, case, WARPS)
    if check:
        trial(case, builds, SCREEN)
        print(
            "checked",
            case,
            {k: (r["loop_ld"], r["loop_st"]) for k, r in builds[1].items()},
            flush=True,
        )
        return
    screen = trial(case, builds, SCREEN, 7, builds[0])
    times = screen["timing"]["median_us"]
    chosen = {k: min((f"{k}.{w}" for w in WARPS), key=times.get) for k in fns}
    names = sorted(set(chosen.values()) | {f"{k}.4" for k in fns})
    pairs = {k: (chosen["alias"], chosen[k]) for k in fns}
    pairs.update({f"{k}.4": ("alias.4", f"{k}.4") for k in fns})
    pairs["hoist_sink"] = chosen["hoist"], chosen["both"]
    pairs["hoist_sink.4"] = "hoist.4", "both.4"
    rows = []
    for seed in SEEDS:
        row = trial(case, builds, seed, 15, names)
        us = row["timing"]["samples_us"]
        row["ratios"] = {k: median(a / b for a, b in zip(us[x], us[y], strict=True)) for k, (x, y) in pairs.items()}
        rows.append(row)
    summary = dict(
        case=case,
        chosen=chosen,
        us={k: median(r["timing"]["median_us"][k] for r in rows) for k in names},
        ratios={k: median(r["ratios"][k] for r in rows) for k in pairs},
    )
    print(summary, flush=True)
    return dict(
        summary=summary,
        evidence=builds[1],
        screen=screen,
        pairs=pairs,
        confirmations=rows,
    )


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires Python assertions. Disable optimized mode.")
    if args.output and args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    if args.output and not args.output.parent.is_dir():
        parser.error(f"Output directory does not exist: {args.output.parent}")
    return args


def main():
    args = parse_args(__doc__)
    torch.set_num_threads(1)
    fns, generated = kernels()
    hashes = {Path(p).name: common.sha(p) for p in (native.__file__, __file__, common.__file__, SOURCE)}
    report = dict(
        pin=PIN,
        hashes=hashes,
        generated=generated,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
        options=OPTIONS,
        groups=GROUPS,
        repetitions=REPS,
        edges=[],
        cases=[],
    )
    for case in EDGES:
        report["edges"].append(dict(case=case, checks=trial(case, build(fns, case, [4]), SCREEN)))
        print("edge", case, flush=True)
    for case in CASES:
        result = study(case, fns, args.check)
        if result is not None:
            report["cases"].append(result)
    assert hashes[Path(native.__file__).name] == common.sha(native.__file__)
    if args.output:
        common.write(args.output, report)


if __name__ == "__main__":
    main()
