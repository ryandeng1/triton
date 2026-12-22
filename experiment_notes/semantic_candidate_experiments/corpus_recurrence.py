"""TorchAO fused rotary embedding and Hadamard transform, before FP8 quantization.

The per-head maximum is carried across iterations. Sine and cosine reads
advance with the loop counter. The butterfly's scratch buffer belongs to one
program and is overwritten before each use, so timed launches need no reset.
"""
from functools import cache
import math

import torch
import triton

from corpus_sources import TORCHAO, load

PROVENANCE = {
    "repository": TORCHAO["repository"],
    "revision": TORCHAO["revision"],
    "path": "torchao/prototype/attention/quantization/triton_hadamard_rope_qkv_quantization.py",
    "function": "hadamard_rope_single_phase1_kernel",
    "source_sha256": "36df536cdfff83d6caa24a6df1e119e1ef275bff6093f13446a6a9f047b10c5f",
    "wrapper_lines": [335, 453],
    "helper": {
        "path": "torchao/prototype/attention/quantization/triton_hadamard_utils.py",
        "function": "_apply_hadamard",
        "source_sha256": "bb2dc0fc21a3b4c676a9e16da661d93d3fabdc3f3537ef0b1f9ea86e152be3e8",
    },
}


@cache
def _source():
    chunks, _, transform = load(TORCHAO, PROVENANCE["helper"], "_compute_num_chunks", "_hadamard_butterfly_stage",
                                bindings={"torch": torch})
    kernel, = load(TORCHAO, PROVENANCE, bindings={"_apply_hadamard": transform})
    return kernel, chunks


# Exercise all upstream autotune configurations and both rotation layouts.
# The one-head example has no peer. Odd lengths exercise masked final reads.
_SHAPES = (
    (1, 127, 1, 64, False, torch.bfloat16),
    (1, 512, 8, 64, True, torch.float16),
    (2, 1025, 12, 128, False, torch.bfloat16),
    (2, 2049, 16, 256, True, torch.bfloat16),
)


@cache
def _launches():
    kernel, _ = _source()
    return {f"hadamard_b{b}_s{s}_h{h}_d{d}_w{cfg.num_warps}": (b, s, h, d, interleaved, dtype, cfg)
            for b, s, h, d, interleaved, dtype in _SHAPES for cfg in kernel.configs}


def cases():
    return dict.fromkeys(_launches(), "hadamard_rope")


def _reference(x, cos, sin, interleaved, chunks, size):
    # Independent dense fp64 matrix multiplication avoids duplicating the
    # kernel's scratch exchanges, barrier ordering or accumulation order.
    b, s, h, d = x.shape
    x = x.double()
    if interleaved:
        partner = torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2)
    else:
        first, second = x.chunk(2, dim=-1)
        partner = torch.cat((-second, first), -1)
    rotated = x * cos[:, None, :] + partner * sin[:, None, :]
    basis = torch.tensor([[1., 1.], [1., -1.]], device=x.device, dtype=torch.float64)
    matrix = basis
    while matrix.shape[0] < d:
        matrix = torch.kron(matrix, basis)
    expected = (rotated @ matrix / math.sqrt(d)).transpose(1, 2)
    padded = torch.nn.functional.pad(expected, (0, 0, 0, chunks * size - s))
    maxima = padded.reshape(b, h, chunks, size, d).abs().amax(dim=(-1, -2))
    # The last scratch write is the pair of unnormalized half-width
    # transforms immediately before the last stage, even for masked tokens.
    last = rotated[:, size - 1::size].transpose(1, 2)
    last = torch.nn.functional.pad(last, (0, 0, 0, chunks - last.shape[2]))
    half = matrix[:d // 2, :d // 2]
    scratch = (last.reshape(b, h, chunks, 2, d // 2) @ half).flatten(-2)
    return expected, maxima.flatten(), scratch


def prepare(case, seed):
    b, s, h, d, interleaved, dtype, config = _launches()[case]
    kernel, num_chunks = _source()
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(b, s, h, d, device="cuda", dtype=dtype, generator=rng)
    phase = torch.randn(s, d // 2, device="cuda", dtype=torch.float32, generator=rng)
    phase = phase.repeat_interleave(2, dim=1) if interleaved else phase.repeat(1, 2)
    cos, sin = phase.cos(), phase.sin()
    chunks = num_chunks(x.device, b, h, s)
    size = triton.cdiv(s, chunks)
    output = torch.empty((b, h, s, d), device=x.device, dtype=dtype)
    scratch = torch.empty((b, h, chunks, d), device=x.device, dtype=torch.float32)
    maxima = torch.empty(b * h * chunks, device=x.device, dtype=torch.float32)
    args = (x, cos, sin, output, scratch, maxima, *x.stride(), *output.stride(), *scratch.stride(),
            s, h, d // 2, size, chunks, d, d.bit_length() - 1, dtype == torch.bfloat16, interleaved)
    expected, peaks, temp = _reference(x, cos, sin, interleaved, chunks, size)
    originals = tuple(v.clone() for v in (x, cos, sin))

    def reset():
        for v in (output, scratch, maxima):
            v.fill_(float("nan"))

    def validate():
        if not all(torch.equal(v, saved) for v, saved in zip((x, cos, sin), originals)):
            raise AssertionError(f"input changed in {case}")
        torch.testing.assert_close(output.double(), expected, rtol=0.5 * torch.finfo(dtype).eps + 2e-6, atol=2e-6)
        torch.testing.assert_close(maxima.double(), peaks, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(scratch.double(), temp, rtol=2e-6, atol=2e-5)

    return kernel.fn, args, (b, h, chunks), config.all_kwargs(), reset, validate
