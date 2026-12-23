"""Paired warm CUDA graph comparison with native PyTorch CUDA operators.

Run with --output DIR to tune and measure. --profile replays the frozen
winners under NVTX after checking their binaries and exact paired outputs.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "results/work_comparison_final"
OPS = HERE.parents[2] / "tritonbench/tritonbench/operators"
TUTORIAL = HERE.parents[1] / "python/tutorials/03-matrix-multiplication.py"
CASES = [f"{op}_4096x{n}" for op in ("softmax", "layer") for n in (1024, 2048, 4096)]
CASES += [f"mm_{n}" for n in (512, 1024, 2048)]
SEEDS = (11, 22, 33)
CALLS = 32
EPS = 1e-5


def definitions(path, names):
    # Skip imports, top-level benchmarks and the autotuner decorator. Preserve
    # the source bodies, @triton.jit and file/line attribution.
    tree = ast.parse(path.read_text())
    selected = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(selected) == len(names)
    for fn in selected:
        fn.decorator_list = [d for d in fn.decorator_list if ast.unparse(d) == "triton.jit"]
    ctx = dict(__name__=path.stem, triton=triton, tl=tl, libdevice=libdevice, is_hip=lambda: False)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), ctx)
    return ctx


softmax = definitions(OPS / "softmax/operator.py", ["softmax_kernel", "_softmax_heuristic"])
layer = definitions(OPS / "layer_norm/tutorial.py", ["_layer_norm_fwd_row", "_moments"])
mm = definitions(TUTORIAL, ["matmul_kernel", "get_cuda_autotune_config", "leaky_relu"])
# First eight CUDA configs are for half inputs, followed by the FP8 section.
MM_CONFIGS = [dict(c.kwargs, ACTIVATION="", num_warps=c.num_warps, num_stages=c.num_stages)
              for c in mm["get_cuda_autotune_config"]()[:8]]


class Case:
    def bind(self, config=None):
        if config is not None:
            self.opts = dict(config)
            self.grid = (triton.cdiv(self.n, config["BLOCK_SIZE_M"]) * triton.cdiv(self.n, config["BLOCK_SIZE_N"]),)
        fn, args, grid, opts = self.fn, self.args, self.grid, self.opts
        def run():
            return fn[grid](*args, **opts)
        kernel = run()
        return run, kernel

    def check(self, run):
        for tensor in self.actual + self.expected:
            tensor.fill_(float("nan"))
        self.native()
        run()
        for x, y in zip(self.actual, self.expected, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)


def make_case(name, seed):
    torch.manual_seed(seed)
    c = Case()
    op, dims = name.split("_")
    n = c.n = int(dims.split("x")[-1])
    m = n if op == "mm" else 4096

    def rand(shape, lo, hi):
        return torch.randint(lo, hi, shape, device="cuda").half()

    y = torch.empty((m, n), device="cuda", dtype=torch.float16)
    z = torch.empty_like(y)
    c.actual, c.expected = [y], [z]
    c.grid = (m,)
    if op == "mm":
        a, b = rand((m, n), -1, 2), rand((n, n), -1, 2)
        c.fn = mm["matmul_kernel"]
        c.args = a, b, y, m, n, n, *a.stride(), *b.stride(), *y.stride()
        c.native = lambda: torch.mm(a, b, out=z)
    else:
        # Balanced random signs within adjacent pairs. Avoid reduction-order
        # ambiguity in the exact check, with nonconstant rows and affine terms.
        h = rand((m, n // 2), 0, 2) * 2 - 1
        x = torch.stack((h, -h), -1).view(m, n) + rand((m, 1), 16, 32)
        if op == "softmax":
            c.fn = softmax["softmax_kernel"]
            block = triton.next_power_of_2(n)
            warps, stages = softmax["_softmax_heuristic"](block, n)
            c.opts = dict(BLOCK_SIZE=block, num_warps=warps, num_stages=stages)
            c.args = y, x, n, n, n
            c.native = lambda: torch.softmax(x, dim=-1, out=z)
        else:
            w, b = rand((n,), -16, 17) / 8, rand((n,), -16, 17) / 8
            for outputs in (c.actual, c.expected):
                outputs.extend(torch.empty((m, 1), device="cuda", dtype=torch.float32) for _ in range(2))
            c.fn = layer["_layer_norm_fwd_row"]
            c.opts = dict(num_warps=min(max(triton.next_power_of_2(n) // 256, 1), 8), num_ctas=1)
            c.args = x, y, w, b, *c.actual[1:], n, n, EPS
            def native():
                # The out overload can insert copies after the native kernel.
                c.expected[:] = torch.native_layer_norm(x, [n], w, b, EPS)
            c.native = native
    return c


def graph(run):
    for _ in range(10):
        run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        for _ in range(CALLS):
            run()
    for _ in range(4):
        g.replay()
    torch.cuda.synchronize()
    return g


def time_graphs(graphs, rounds, phase):
    samples = {key: [] for key in graphs}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(rounds):
        order = list(graphs)
        if len(order) > 2:
            index = i % len(order)
            order = order[index:] + order[:index]
        elif (i + phase) % 2:
            order.reverse()
        for key in order:
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            samples[key].append(start.elapsed_time(end) * 1e3 / CALLS)
    return samples


def tune(name):
    c = make_case(name, 1)
    graphs = {}
    for i, config in enumerate(MM_CONFIGS):
        run, _ = c.bind(config)
        c.check(run)
        graphs[i] = graph(run)
    measurements = time_graphs(graphs, 16, 0)
    times = [median(s) for s in measurements.values()]
    return dict(winner=MM_CONFIGS[times.index(min(times))], medians_us=times)


def environment():
    # Native PyTorch dispatch is opaque. Verify linked CUDA library files,
    # which cannot guarantee that cuBLAS chose the same internal algorithm.
    paths = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                    if any(s in line for s in ('libtorch_cuda.so', 'libcublas.so', 'libcublasLt.so'))})
    hashes = {}
    for path in paths:
        with open(path, 'rb') as f:
            hashes[Path(path).name] = hashlib.file_digest(f, 'sha256').hexdigest()
    assert len(hashes) >= 3
    return dict(torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), library_sha256=hashes,
                allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)


def info(case, kernel):
    return dict(cubin=hashlib.sha256(kernel.asm['cubin']).hexdigest(),
                ttir=hashlib.sha256(kernel.asm['ttir'].encode()).hexdigest(), function=kernel.name,
                options=case.opts, grid=case.grid[0], registers=kernel.n_regs, spills=kernel.n_spills,
                shared=kernel.metadata.shared, warps=kernel.metadata.num_warps, stages=kernel.metadata.num_stages)


def spread(a):
    q = quantiles(a, n=10, method="inclusive")
    return dict(p10=q[0], median=median(a), p90=q[8])


def benchmark(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'bench-11.json').exists():
        raise FileExistsError(out)
    env = environment()
    tune_results = {name: tune(name) for name in args.cases if name.startswith('mm')}
    (out / 'tuning.json').write_text(json.dumps(dict(configs=MM_CONFIGS, results=tune_results), indent=2) + '\n')
    for phase, seed in enumerate(SEEDS):
        results = {}
        for name in (reversed(args.cases) if phase % 2 else args.cases):
            c = make_case(name, seed)
            run, kernel = c.bind(tune_results.get(name, {}).get("winner"))
            c.check(run)
            graphs = {"triton": graph(run), "torch": graph(c.native)}
            captured_native = list(c.expected)
            samples = time_graphs(graphs, args.rounds, phase)
            c.check(graphs["triton"].replay)
            for output in captured_native:
                output.fill_(float("nan"))
            graphs["torch"].replay()
            for x, y in zip(c.actual, captured_native, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            ratios = [a / b for a, b in zip(samples["triton"], samples["torch"], strict=True)]
            results[name] = dict(triton=info(c, kernel), exact_all_outputs=True, samples_us=samples,
                                 latency_us={k: spread(v) for k, v in samples.items()}, triton_over_torch=spread(ratios))
            print(seed, name, *(round(median(s), 4) for s in samples.values()), spread(ratios), flush=True)
        data = dict(seed=seed, environment=env, calls_per_graph=CALLS, rounds=args.rounds,
                    first="torch" if phase % 2 else "triton", results=results)
        (out / f'bench-{seed}.json').write_text(json.dumps(data, indent=2) + '\n')


def profile(args):
    bench = json.loads((args.output / f'bench-{args.seed}.json').read_text())
    if environment() != bench['environment']:
        raise ValueError("Device, PyTorch libraries or version changed")
    for name in args.cases:
        ref = bench['results'][name]['triton']
        case = make_case(name, args.seed)
        run, kernel = case.bind(ref['options'] if name.startswith("mm") else None)
        if info(case, kernel) != ref:
            raise ValueError(f"Triton binary or config mismatch for {name}")
        case.check(run)
        for pair in range(args.pairs):
            variants = [('triton', run), ('torch', case.native)]
            for label, fn in (reversed(variants) if pair % 2 else variants):
                for _ in range(15):
                    fn()
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range(f"work_{name}_{pair}_{label}"):
                    fn()
                torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--pairs', type=int, default=1)
    p.add_argument('--rounds', type=int, default=40)
    p.add_argument('--seed', type=int, default=11, choices=SEEDS)
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    args = p.parse_args()
    if args.rounds < 2 or args.pairs < 1:
        p.error("Use at least 2 timing rounds and 1 profiling pair")
    with torch.cuda.stream(torch.cuda.Stream()):
        (profile if args.profile else benchmark)(args)


if __name__ == '__main__':
    main()
