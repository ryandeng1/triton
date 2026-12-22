"""Separate constructed stress test for guarded participation and competing work.

Two groups of rows use per-feature affine weights. Other programs copy a
variable prefix of separate rows. Changing copy traffic leaves the loop,
the binary, the grid and the number of loop participants unchanged.
"""
import torch
import triton
import triton.language as tl

PROVENANCE = {"repository": "constructed", "function": "affine_and_copy"}


@triton.jit
def affine_and_copy(X, W, B, Y, Src, Dst, copy_width, N: tl.constexpr, BLOCK: tl.constexpr):
    r, group = tl.program_id(0), tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    if group < 2:
        start = (r * 2 + group) * N
        for i in range(0, N, BLOCK):
            idx = i + offsets
            x = tl.load(X + start + idx)
            w = tl.load(W + idx)
            b = tl.load(B + idx)
            tl.store(Y + start + idx, x * w + b)
    else:
        dst = ((group - 2) * tl.num_programs(0) + r) * BLOCK + offsets
        live = offsets < copy_width
        tl.store(Dst + dst, tl.load(Src + dst, live, other=0.), live)


def cases():
    return {f"affine_{rows}_{block}_{width}": "affine_copy"
            for block in (1024, 2048) for rows in (96, 256, 512, 768, 1024) for width in (0, block)}


def prepare(case, seed):
    _, rows, block, width = case.split("_")
    rows, block, width = int(rows), int(block), int(width)
    n = 8 * block
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((2 * rows, n), device="cuda", generator=gen)
    w, b = torch.randn((2, n), device="cuda", generator=gen).unbind()
    y = torch.empty_like(x)
    src = torch.randn((6 * rows, block), device="cuda", generator=gen)
    dst = torch.empty_like(src)
    reference = torch.addcmul(b, x, w)
    saved = tuple(v.clone() for v in (x, w, b, src))

    def reset():
        y.fill_(float("nan"))
        dst.fill_(-10.)

    def validate():
        torch.testing.assert_close(y, reference, rtol=1e-6, atol=1e-6)
        if not torch.equal(dst[:, :width], src[:, :width]) or not (dst[:, width:] == -10.).all():
            raise AssertionError("incorrect copy")
        if not all(torch.equal(v, orig) for v, orig in zip((x, w, b, src), saved)):
            raise AssertionError("input changed")

    args = (x, w, b, y, src, dst, width, n, block)
    return affine_and_copy, args, (rows, 8, 1), {"num_warps": 2}, reset, validate
