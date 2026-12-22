"""SGLang diffusion GroupNorm + SiLU, chunked path.

Use the upstream two statistics kernels to prepare inputs. The final apply
kernel fully overwrites disjoint output, so its timed launches need no reset.
"""

from functools import cache

import torch
import torch.nn.functional as F
import triton

from corpus_sources import SGLANG, load


PROVENANCE = {
    "repository": SGLANG["repository"],
    "revision": SGLANG["revision"],
    "path": "python/sglang/kernels/ops/diffusion/norm/group_norm_silu_triton.py",
    "function": "_group_norm_apply_kernel",
    "source_sha256": "d3e79c4d05d7dd1b31cf6f09327747a4726b51a079d988ff37c9340371dcbbcf",
    "wrapper_lines": [258, 333],
}


@cache
def _kernels():
    return load(SGLANG, PROVENANCE, "_group_norm_stats_kernel", "_group_norm_finalize_stats_kernel")


# Diffusion feature maps with increasing batch sizes, all upstream dtypes
# and partial chunks. Include single-row and multi-group controls.
_LAUNCHES = {
    f"gn_{dtype}_g{groups}_b{batch}_c{channels}_s{side}": (getattr(torch, dtype), groups, batch, channels, side)
    for dtype, groups, channels, side, batches in (
        ("bfloat16", 1, 320, 64, (1, 2, 4, 8, 16)),
        ("float16", 1, 640, 32, (2, 4, 8, 16)),
        ("float32", 1, 1280, 16, (2, 8, 16)),
        ("bfloat16", 1, 256, 63, (2, 8)),
        ("bfloat16", 8, 640, 64, (2,)),
        ("float16", 32, 1280, 96, (2,)),
    ) for batch in batches
}


def cases():
    return dict.fromkeys(_LAUNCHES, "group_norm_silu")


@torch.no_grad()
def prepare(case, seed):
    stats_kernel, finalize_kernel, apply_kernel = _kernels()
    dtype, groups, batch, channels, side = _LAUNCHES[case]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(batch, channels, side, side, dtype=dtype, device="cuda", generator=rng)
    weight, bias = torch.randn(2, channels, dtype=dtype, device="cuda", generator=rng).unbind()
    y = torch.empty_like(x)
    eps = 1e-5

    # Mirror _launch_chunked, including the scalar-affine path exclusion.
    block, blocks = 4096, 2
    spatial, cpg = side * side, channels // groups
    size, rows = spatial * cpg, batch * groups
    chunks = triton.cdiv(size, block * blocks)
    if size < (1 << 18) or (spatial % (block * blocks) == 0 and chunks >= 64):
        raise ValueError(f"provider would not use the selected apply kernel in {case}")
    partial = torch.empty((rows, chunks), dtype=torch.float32, device="cuda")
    squares = torch.empty_like(partial)
    stats = torch.empty((rows, 2), dtype=torch.float32, device="cuda")
    grid = (rows, chunks, 1)
    options = {"num_warps": 8, "num_stages": 3}
    layout = (channels, spatial, groups, cpg, size, chunks, block, blocks)
    stats_kernel[grid](x.flatten(), partial, squares, *layout, **options)
    reduce_block = min(1024, triton.next_power_of_2(chunks))
    finalize_kernel[(rows,)](partial, squares, stats, chunks, size, eps, reduce_block, num_warps=4, num_stages=2)
    args = (x.flatten(), weight, bias, y.flatten(), stats, *layout)
    inputs = (x, weight, bias, stats)
    original = tuple(v.clone() for v in inputs)
    reference = F.silu(F.group_norm(x.float(), groups, weight.float(), bias.float(), eps))

    def reset():
        y.fill_(float("nan"))

    def validate():
        if not all(torch.equal(v, saved) for v, saved in zip(inputs, original)):
            raise AssertionError(f"apply kernel modified an input in {case}")
        # One final cast, plus allowance for fp32 reduction and sigmoid error.
        torch.testing.assert_close(y.float(), reference, rtol=0.5 * torch.finfo(dtype).eps + 3e-6, atol=5e-6)

    return apply_kernel, args, grid, options, reset, validate
