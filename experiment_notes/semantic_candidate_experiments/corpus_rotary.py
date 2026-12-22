"""SGLang diffusion rotary embeddings with every upstream autotune config.

The output is disjoint and fully overwritten. Poison it before validation.
The selector only sees the actual kernel arguments and compiler metadata.
"""

from functools import cache

import torch
import triton

from corpus_sources import SGLANG, load


PROVENANCE = {
    "repository": SGLANG["repository"],
    "revision": SGLANG["revision"],
    "path": "python/sglang/kernels/ops/diffusion/rope/rotary_triton.py",
    "function": "_rotary_embedding_kernel",
    "source_sha256": "de6176c23794601b5bc6a30d61879986f837973a8a206f36e35853e95170f478",
    "wrapper_lines": [84, 125],
}


@cache
def _kernel():
    return load(SGLANG, PROVENANCE)[0]


# (batch, tokens, heads, head size). Head widths cover a single trip,
# partially filled last tiles and up to four iterations per program.
_SHAPES = ((1, 128, 8, 64), (2, 512, 12, 96), (1, 2048, 24, 128), (2, 1024, 16, 256))


@cache
def _launches():
    # Unwrap @triton.autotune to benchmark each configuration independently.
    launches = {}
    for config in _kernel().configs:
        options = config.all_kwargs()
        bh = options.pop("BLOCK_HEADS")
        bd = options.pop("BLOCK_HS_HALF")
        for b, t, h, d in _SHAPES:
            case = f"rope_b{b}_t{t}_h{h}_d{d}_bh{bh}_bd{bd}"
            launches[case] = (b, t, h, d, bh, bd, options)
    return launches


def cases():
    return dict.fromkeys(_launches(), "rotary_embedding")


def prepare(case, seed):
    b, t, h, d, bh, bd, options = _launches()[case]
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(b * t, h, d, dtype=torch.bfloat16, device="cuda", generator=generator)
    phase = torch.randn(t, d // 2, dtype=torch.float32, device="cuda", generator=generator)
    cos, sin = phase.cos(), phase.sin()
    originals = tuple(v.clone() for v in (x, cos, sin))
    out = torch.empty_like(x)
    args = (out, x, cos, sin, h, d, t, *out.stride()[:2], *x.stride()[:2], cos.stride(0), sin.stride(0), bh, bd)
    grid = (b * t, triton.cdiv(h, bh), 1)

    # Independently apply the complex phase rotation in float32. Broadcast
    # the token rows over batches and heads, including the final partial tile.
    pairs = torch.view_as_complex(x.float().view(b, t, h, d // 2, 2))
    rotated = pairs * torch.complex(cos, sin)[None, :, None, :]
    expected = torch.view_as_real(rotated).reshape_as(x)

    def reset():
        out.fill_(float("nan"))

    def validate():
        if not all(torch.equal(v, saved) for v, saved in zip((x, cos, sin), originals)):
            raise AssertionError(f"rotary embedding changed its inputs in {case}")
        # Half a bf16 ulp plus a small fp32 cancellation allowance.
        torch.testing.assert_close(out.float(), expected, rtol=2**-8, atol=2e-6)

    return _kernel().fn, args, grid, dict(options), reset, validate
