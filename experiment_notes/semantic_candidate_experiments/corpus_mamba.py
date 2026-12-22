"""SGLang Mamba inter-chunk state passing with sequence boundaries.

Use the provider's ordinary batching mode, without initial states. The
kernel overwrites every intermediate and final state on each invocation.
"""
from functools import cache

import torch
import triton

from corpus_sources import SGLANG, load


PROVENANCE = {
    "repository": SGLANG["repository"],
    "revision": SGLANG["revision"],
    "path": "python/sglang/kernels/ops/mamba/triton_ops/ssd_state_passing.py",
    "function": "_state_passing_fwd_kernel",
    "source_sha256": "e5c5ea8e7f8b41176f2d0ab3defcd56d3dbc4d2b2d0fa45adf4aa4b1650eee39",
    "wrapper_lines": [188, 281],
}


@cache
def _kernel():
    return load(SGLANG, PROVENANCE, strip_registration=True)[0]


# Bind individual upstream autotune tiles (lines 18-32). Include a single
# x tile, a masked last tile, partial last chunks and a no-sequence control.
_LAUNCHES = {
    f"mamba_b{b}_h{h}_c{c}_d{d}_block{block}_seq{int(seq)}": (b, h, c, d, block, seq)
    for b, h, c, d, block, seq in (
        (1, 8, 4, 512, 512, True),
        (1, 8, 4, 512, 64, True),
        (2, 16, 17, 960, 128, True),
        (4, 32, 17, 4096, 256, True),
        (4, 32, 17, 4096, 256, False),
        (2, 16, 64, 8192, 512, True),
        (8, 32, 64, 2048, 128, True),
    )
}


def cases():
    return dict.fromkeys(_LAUNCHES, "mamba_state_passing")


@torch.no_grad()
def prepare(case, seed):
    batch, heads, chunks, dim, block, has_seq = _LAUNCHES[case]
    chunk = 128
    length = chunks * chunk - (23 if chunks == 17 else 0)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    states = torch.randn(batch, chunks, heads, dim, generator=rng, device="cuda", dtype=torch.float32)
    out = torch.empty_like(states)
    final = torch.empty((batch, heads, dim), device="cuda", dtype=torch.float32)
    decay = -torch.rand(batch, heads, chunks, chunk, generator=rng, device="cuda") / chunk
    decay.flatten(2)[:, :, length:] = 0
    cumsum = decay.cumsum(dim=-1)
    tokens = torch.arange(length, dtype=torch.int32, device="cuda")
    shift = torch.arange(batch, dtype=torch.int32, device="cuda")[:, None] * 7
    seq = (tokens + shift) // (3 * chunk - 17)

    # The selector accepts concrete tensor/scalar bindings only. Supply
    # unused tensors for the wrapper's None arguments and preserve its zero
    # strides. The corresponding constexpr branches are statically disabled.
    init = torch.zeros(1, dtype=states.dtype, device="cuda")
    offsets = torch.zeros(1, dtype=torch.int32, device="cuda")
    if not has_seq:
        seq = torch.zeros_like(offsets)
    args = (states, out, final, cumsum, init, seq, offsets, 0, dim, chunks, length if has_seq else 0, chunk,
            *states.stride(), *out.stride(), *final.stride(), cumsum.stride(0), cumsum.stride(2), cumsum.stride(1),
            cumsum.stride(3), 0, 0, 0, *(seq.stride() if has_seq else (0, 0)), False, has_seq, False, block)
    inputs = (states, cumsum, init, seq, offsets)
    saved = tuple(v.clone() for v in inputs)

    # The state entering chunk 0 is zero. A sequence change between
    # successive chunk ends clears the contribution from the previous state.
    scales = cumsum[..., -1].double().exp().transpose(1, 2)
    if has_seq:
        ends = torch.nn.functional.pad(seq, (0, chunks * chunk - length), mode="replicate")[:, chunk - 1::chunk]
        scales[:, 1:] *= (ends[:, 1:] == ends[:, :-1]).unsqueeze(-1)
    current = torch.zeros_like(final, dtype=torch.float64)
    expected = torch.empty_like(out)
    for c in range(chunks):
        expected[:, c] = current
        current = states[:, c].double() + scales[:, c, :, None] * current
    last = current.float()

    def reset():
        out.fill_(float("nan"))
        final.fill_(float("nan"))

    def validate():
        if not all(torch.equal(v, original) for v, original in zip(inputs, saved)):
            raise AssertionError(f"input modified in {case}")
        torch.testing.assert_close(out, expected, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(final, last, rtol=2e-6, atol=2e-6)

    return _kernel(), args, (triton.cdiv(dim, block), batch, heads), {}, reset, validate
