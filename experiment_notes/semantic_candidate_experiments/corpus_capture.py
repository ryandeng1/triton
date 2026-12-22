"""Observe upstream CUDA launches and probe prefetch without replaying user data.

Run in a fresh, single-process interpreter with a private Triton cache. Observe
compiler options and resolved launch metadata. Defer candidate compilation
until outside the provider (including any CUDA graph capture).
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import importlib.util
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import torch
import triton
from triton import knobs
from triton._C import libtriton
from triton.compiler import ASTSource, CompiledKernel
from triton.experimental.semantic_contracts import native, prefetch
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = HERE / "results/corpus_final/protocol.json"


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def environment(*scripts):
    protocol = json.loads(PROTOCOL.read_text())
    files = [__file__, native.__file__, prefetch.__file__, HERE / "participation_experiment.py", *scripts]
    hashes = {Path(f).name: digest(f) for f in files}
    for name in ("native.py", "prefetch.py", "participation_experiment.py"):
        if hashes[name] != protocol[name]:
            raise RuntimeError(f"policy changed: {name}")
    return dict(torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                compiler=digest(libtriton.__file__), scripts=hashes, protocol=digest(PROTOCOL),
                checkout=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def save(path, data):
    with (gzip.open(path, "xt") if path.suffix == ".gz" else path.open("x")) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def describe(value):
    if isinstance(value, torch.Tensor):
        return dict(dtype=str(value.dtype), shape=list(value.shape), stride=list(value.stride()), device=str(value.device))
    if isinstance(value, (tuple, list)):
        return [describe(v) for v in value]
    if isinstance(value, triton.language.constexpr):
        return describe(value.value)
    if type(value) in (int, bool, str) or value is None:
        return value
    if type(value) is float or isinstance(value, (torch.dtype, triton.language.dtype)):
        return str(value)
    return dict(type=type(value).__qualname__)


def describe_kernel(kernel):
    src = kernel.src
    info = dict(name=kernel.name, hash=kernel.hash, cubin_bytes=len(kernel.asm.get("cubin", b"")))
    if isinstance(src, ASTSource):
        info.update(body=sha256(src.fn.src.encode()).hexdigest(), module=src.fn.module,
                    signature=describe(list(src.signature.values())),
                    constants={str(k): describe(v) for k, v in src.constants.items()})
    return info


@contextmanager
def compilations():
    """Record compiler work separately from disk or memory cache hits."""
    events = {}
    original = knobs.compilation.listener

    def listener(**event):
        if original:
            original(**event)
        item = dict(cache_hit=event["cache_hit"], us=event["times"].total)
        events.setdefault(event["metadata"]["hash"], item)

    with patch.object(knobs.compilation, "listener", listener):
        yield events


class Census:
    """One launch key per workload, specialization, grid and argument metadata."""

    def __init__(self):
        self.workloads = {}
        self.binaries = {}
        self.launches = {}
        self.options = {}
        self.pending = {}

    @contextmanager
    def observe(self, case):
        # Triton may change num_warps during lowering. Keep the original
        # options instead of reconstructing them from the output metadata.
        compile_jit, metadata = JITFunction._do_compile, CompiledKernel.launch_metadata

        def compile_wrapper(fn, key, signature, device, constexprs, options, attrs, warmup):
            result = compile_jit(fn, key, signature, device, constexprs, options, attrs, warmup)
            if result is not None:
                self.options[result.hash] = vars(options)
            return result

        def launch(kernel, grid, stream, *args):
            result = metadata(kernel, grid, stream, *args)
            values = describe(args)
            key = (case, kernel.hash, tuple(grid), json.dumps(values, sort_keys=True))
            if key not in self.launches:
                self.launches[key] = dict(case=case, binary=kernel.hash, grid=tuple(grid), args=values, calls=0)
                if kernel.hash not in self.binaries:
                    self.pending[kernel.hash] = kernel
            self.launches[key]["calls"] += 1
            return result

        with (patch.object(JITFunction, "_do_compile", compile_wrapper),
              patch.object(CompiledKernel, "launch_metadata", launch)):
            yield

    def probe(self, base, events):
        info = describe_kernel(base)
        opts = self.options.get(base.hash)
        info.update(compilation=events.get(base.hash), probes={})
        if not opts or not isinstance(base.src, ASTSource) or base.src.fn.is_gluon():
            return dict(info, status="outside captured Triton JIT")
        info["options"] = {k: describe(v) for k, v in opts.items() if k != "extern_libs"}
        excluded = ("clc", "launch_cooperative_grid", "ir_override", "enable_drf_prefetch", "instrumentation_mode")
        if opts["num_ctas"] != 1 or any(opts.get(k) for k in excluded):
            return dict(info, status="unsupported launch options")
        device = torch.cuda.current_device()
        resources = {"base": native._cuda_kernel_residency(base, device)}
        info["resources"] = resources
        info["ttir_loops"] = base.asm.get("ttir", "").count("scf.for ")
        facts = None
        for name in ("prefetch", "shared"):
            try:
                alt = triton.compile(base.src, target=base.metadata.target, options=dict(
                    opts, enable_drf_prefetch=True, drf_prefetch_shared_body=name == "shared"))
                changed = alt.asm["cubin"] != base.asm["cubin"]
                data = getattr(alt.metadata, "drf_prefetch", None)
                info["probes"][name] = dict(hash=alt.hash, compilation=events.get(alt.hash), changed=changed,
                                            cubin_bytes=len(alt.asm["cubin"]), facts=data)
                if not data:
                    break
                if changed and (facts is None or data == facts):
                    resources[name] = native._cuda_kernel_residency(alt, device)
                    facts = data
            except OutOfResources as exc:
                info["probes"].setdefault(name, {})["unavailable"] = str(exc)
        if facts:
            status = "has candidate"
        elif any(p.get("facts") or p.get("unavailable") for p in info["probes"].values()):
            status = "no distinct loadable variant"
        else:
            status = "no participation metadata"
        return dict(info, facts=facts, status=status)

    def finish(self, events):
        for key, base in self.pending.items():
            try:
                self.binaries[key] = self.probe(base, events)
            except Exception as exc:
                self.binaries[key] = dict(describe_kernel(base), status="probe error", error=repr(exc))
        self.pending.clear()
        for row in self.launches.values():
            info = self.binaries[row["binary"]]
            if info.get("facts") and "decision" not in row:
                facts = info["facts"]
                trips = prefetch._trip_count(facts, dict(enumerate(info["signature"])), row["args"])
                row["decision"] = prefetch._decide(native._grid_tuple(row["grid"]), facts, trips, info["resources"])

    def write(self, output, env):
        rows = list(self.launches.values())
        bins = list(self.binaries.values())
        totals = dict(workloads=Counter(w["status"] for w in self.workloads.values()), launches=len(rows),
                      bodies=len({b["body"] for b in bins if "body" in b}), binaries=len(bins),
                      status=Counter(b["status"] for b in bins),
                      with_loop=sum(bool(b.get("ttir_loops")) for b in bins),
                      selected=Counter(r["decision"]["selected"] for r in rows if "decision" in r))
        save(output / "capture.json.gz", dict(environment=env, workloads=self.workloads, binaries=self.binaries,
                                              launches=rows))
        save(output / "summary.json", totals)
        print(json.dumps(totals, indent=2))


class UpstreamTests:
    """Preserve order and take up to three evenly spaced parameter sets per test."""

    def __init__(self, census, events):
        self.census, self.events = census, events

    def pytest_collection_modifyitems(self, config, items):
        groups = defaultdict(list)
        for item in items:
            groups[item.nodeid.split("[")[0]].append(item)
        selected = {g[i] for g in groups.values() for i in (0, len(g) // 2, len(g) - 1)}
        config.hook.pytest_deselected(items=[i for i in items if i not in selected])
        items[:] = [i for i in items if i in selected]

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_call(self, item):
        with self.census.observe(item.nodeid):
            result = yield
        return result

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.census.workloads[report.nodeid] = dict(status=report.outcome)
        if report.when == "teardown":
            self.census.finish(self.events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["tests", "operators"])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.manual_seed(240091)
    torch.set_num_threads(4)
    census = Census()
    code = 0
    with compilations() as events:
        if args.suite == "tests":
            env = environment()
            files = ["compaction", "swiglu", "topk", "reduce", "mxfp", "matmul", "tensor"]
            if importlib.util.find_spec("triton.profiler") is None:
                files.remove("topk")
                census.workloads["test_topk.py"] = dict(status="unavailable", reason="requires triton.profiler")
            paths = [ROOT / "python/triton_kernels/tests" / f"test_{f}.py" for f in files]
            env["tests"] = {p.name: digest(p) for p in paths}
            code = pytest.main(["-s", "--tb=short", "-q", *map(str, paths)], plugins=[UpstreamTests(census, events)])
        else:
            import corpus_operators as operators
            env = environment(operators.__file__)
            for case in operators.cases():
                print(case, flush=True)
                try:
                    with census.observe(case):
                        details = operators.run(case)
                        torch.cuda.synchronize()
                    census.workloads[case] = dict(status="passed", details=details)
                except (Exception, SystemExit) as exc:
                    census.workloads[case] = dict(status="failed", error=f"{type(exc).__name__}: {exc}"[:1500])
                census.finish(events)
        census.finish(events)
        census.write(args.output, env)
    raise SystemExit(code or int(any(b["status"] == "probe error" for b in census.binaries.values())))


if __name__ == "__main__":
    main()
