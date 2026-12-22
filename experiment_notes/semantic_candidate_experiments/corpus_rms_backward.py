"""FlagGems RMSNorm input gradient for wide rows.

Isolate the two-pass dx kernel. Its first loop reduces a weighted dot
product, and its second loop reads the shared weights again to write dx.
The separate weight-gradient kernel is outside this measurement.
"""
from functools import cache

import torch

from corpus_sources import FLAGGEMS, load


PROVENANCE = {
    "repository": FLAGGEMS["repository"],
    "revision": FLAGGEMS["revision"],
    "path": "src/flag_gems/ops/rms_norm.py",
    "function": "rms_norm_grad_dx_loop_kernel",
    "source_sha256": "e6d14cfae83837ab3fb5ad09824565791ff0eaea59b6b4f3d9378a0cfe987898",
    "wrapper_lines": [329, 350],
}


@cache
def _kernel():
    return load(FLAGGEMS, PROVENANCE, strip_registration=True)[0]


# The provider uses a 1024-element block when N exceeds 4096. Cover both
# full and partial final blocks, varying grid size at each fixed width.
_LAUNCHES = {
    f"rms_dx_{dtype}_m{m}_n{n}": (getattr(torch, dtype), m, n)
    for dtype, n, rows in (
        ("float32", 4608, (128, 2048)),
        ("float16", 6656, (256, 4096)),
        ("bfloat16", 8192, (512, 2048)),
    ) for m in rows
}


def cases():
    return dict.fromkeys(_LAUNCHES, "rms_norm_backward")


@torch.no_grad()
def prepare(case, seed):
    dtype, m, n = _LAUNCHES[case]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    kwargs = dict(device="cuda", dtype=dtype, generator=rng)
    x = torch.randn(m, n, **kwargs)
    dy = torch.randn(m, n, **kwargs)
    weight = torch.randn(n, **kwargs)
    eps = 1e-5
    inv_rms = torch.rsqrt(x.float().square().mean(dim=1) + eps)
    dx = torch.empty_like(x)
    args = (x, dy, inv_rms, dx, weight, n, 1, n, 1, n, eps, 1024)
    inputs = (x, dy, inv_rms, weight)
    saved = tuple(v.clone() for v in inputs)

    # Evaluate the RMSNorm derivative in fp64 using the supplied fp32
    # inverse RMS. The kernel accumulates its dot product in fp32.
    inv = inv_rms.double()[:, None]
    weighted = dy.double() * weight.double()
    dot = (x.double() * weighted).mean(dim=1, keepdim=True)
    expected = (weighted * inv - x.double() * (dot * inv.pow(3))).float()

    def reset():
        dx.fill_(float("nan"))

    def validate():
        if not all(torch.equal(v, original) for v, original in zip(inputs, saved)):
            raise AssertionError(f"input modified in {case}")
        # Allow the final cast and fp32 cancellation near zero.
        torch.testing.assert_close(dx.float(), expected, rtol=0.5 * torch.finfo(dtype).eps + 2e-6, atol=2e-6)

    return _kernel(), args, (m, 1, 1), {}, reset, validate
