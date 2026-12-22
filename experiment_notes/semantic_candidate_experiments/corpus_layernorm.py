"""Three TritonBench LayerNorm bodies, kept together as one upstream family.

The fused no-bias provider chooses a block covering the whole row. Its cases
exercise the one-trip fallback. Both Inductor kernels use upstream hidden
widths and autotune choices, with smaller grids added as controls. All
outputs are fully overwritten.
"""
from functools import cache
import os
from pathlib import Path
import subprocess

import torch
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_helpers import libdevice
import triton

from corpus_sources import load


PROVENANCE = {
    "repository": "meta-pytorch/tritonbench",
    "revision": "1456ea53ae184e6d7fc6f1eeafbf8a9e43efead6",
    "fused": {
        "path": "tritonbench/operators/layer_norm/fused_triton.py",
        "source_sha256": "385cd7576ae5ae25253e688f0b37da1a5d5d5d76f367021386f36143271f37ea",
        "function": "_layer_norm_fwd_fused_no_bias",
        "wrapper_lines": [137, 165],
    },
    "inductor": {
        "path": "tritonbench/operators/welford/triton_welford.py",
        "source_sha256": "c0f4d5ee1bb3d98a0ae469ba807ab8aa0344975768904e72fe078cad0b9c30de",
        "function": "triton_red_fused_native_layer_norm_0",
        "three_pass": "triton_red_fused_native_layer_norm_no_welford",
        "wrapper_lines": [228, 282],
    },
}


@cache
def _kernels():
    root = Path(os.environ.get("TRITONBENCH_ROOT", Path(__file__).resolve().parents[3] / "tritonbench"))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if revision != PROVENANCE["revision"]:
        raise ValueError(f"unexpected TritonBench revision {revision}")
    project = dict(name="TritonBench", revision=revision, root=root)
    fused, = load(project, PROVENANCE["fused"])
    source = PROVENANCE["inductor"]
    three_pass, welford = load(project, source, source["three_pass"],
                               bindings=dict(triton_helpers=triton_helpers, libdevice=libdevice))
    return dict(fused=fused, three_pass=three_pass, welford=welford)


# Match the first census shape in each body, then vary the number of
# iterations and final-tile occupancy using the providers' built-in widths.
_LAUNCHES = {f"ln_fused_n{n}": ("fused", 4096, n, None) for n in (1024, 4096, 7680)}
_LAUNCHES.update({
    f"ln_{kind}_m{m}_n{n}_r{block}": (kind, m, n, block)
    for kind in ("welford", "three_pass")
    for m, n, block in (
        (262144, 1024, 1024), (262144, 1536, 1024), (262144, 3072, 1024), (262144, 5120, 2048),
        (4096, 4096, 2048), (256, 6144, 1024),
    )
})


def cases():
    return dict.fromkeys(_LAUNCHES, "layer_norm")


@torch.no_grad()
def prepare(case, seed):
    kind, m, n, block = _LAUNCHES[case]
    kernel = _kernels()[kind]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    eps = 1e-5
    if kind == "fused":
        x = -2.3 + 0.5 * torch.randn(m, n, device="cuda", dtype=torch.float32, generator=rng)
        weight = torch.rand(n, device="cuda", dtype=x.dtype, generator=rng)
        bias = None  # No bias argument in this provider's forward kernel.
        y = torch.empty_like(x)
        mean = torch.empty(m, device="cuda", dtype=torch.float32)
        rstd = torch.empty_like(mean)
        block = min(65536 // x.element_size(), triton.next_power_of_2(n))
        if n > block:
            raise ValueError("feature dimension exceeds provider limit")
        args = (x, y, weight, mean, rstd, x.stride(0), n, eps, block)
        options = {"num_warps": min(max(block // 256, 1), 8)}
    else:
        config, = (c for c in kernel.configs if c.kwargs == {"XBLOCK": 1, "RBLOCK": block})
        options = config.all_kwargs()
        kernel = kernel.fn
        kwargs = dict(device="cuda", dtype=torch.bfloat16, generator=rng)
        weight = torch.randn(n, **kwargs)
        bias = torch.randn(n, **kwargs)
        x = torch.randn(m, n, **kwargs)
        y = torch.empty_like(x)
        mean = torch.empty_strided((m, 1), (1, m if kind == "three_pass" else 1), device="cuda", dtype=torch.float32)
        rstd = torch.empty((m, 1), device="cuda", dtype=torch.float32)
        pointers = (rstd, x, weight, bias, mean, y) if kind == "welford" else (mean, rstd, x, weight, bias, y)
        args = (*pointers, m, n, options.pop("XBLOCK"), options.pop("RBLOCK"))

    inputs = (x, weight) if bias is None else (x, weight, bias)
    saved = tuple(v.clone() for v in inputs)
    expected, mu, inv = torch.native_layer_norm(
        x.float(), (n,), weight.float(), None if bias is None else bias.float(), eps)

    def reset():
        for out in (y, mean, rstd):
            out.fill_(float("nan"))

    def validate():
        if not all(torch.equal(v, original) for v, original in zip(inputs, saved)):
            raise AssertionError(f"input modified in {case}")
        torch.testing.assert_close(mean.view(-1), mu.view(-1), rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(rstd.view(-1), inv.view(-1), rtol=1e-5, atol=2e-6)
        # Bound validation scratch storage even for gigabyte-scale activations.
        # Allow the final output cast and fp32 reduction order differences.
        for out, ref in zip(y.split(16384), expected.split(16384)):
            torch.testing.assert_close(out.float(), ref, rtol=0.5 * torch.finfo(y.dtype).eps + 1e-5, atol=1e-5)

    return kernel, args, (m, 1, 1), options, reset, validate
