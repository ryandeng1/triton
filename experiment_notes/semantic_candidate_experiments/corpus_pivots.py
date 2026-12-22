"""Isolated left-panel pivot launches from two pinned FlagGems operators.

These are one benchmark family. Both kernels permute matrix rows in place.
Call reset() before *each* launch, outside the measured interval, then validate().
The input matrix is synthetic. Its values do not control execution. Pivots
are legal, sequential IPIV swaps, including fixed points and repeated rows.
"""

from functools import cache

import torch
import triton

from corpus_sources import FLAGGEMS, load


PROVENANCE = {
    "repository": FLAGGEMS["repository"],
    "revision": FLAGGEMS["revision"],
    "factor": {
        "path": "src/flag_gems/ops/linalg_lu_factor.py",
        "function": "_lu_factor_apply_panel_pivots_kernel",
        "source_sha256": "d289a4631b85025d474ffe5e7f4a0c584ac5e769a8807780c6ed4cc2b695dd7f",
        "wrapper_lines": [1236, 1253],
    },
    "power": {
        "path": "src/flag_gems/ops/linalg_matrix_power.py",
        "function": "_lu_apply_left_par",
        "source_sha256": "08070bcef826bfd8e76e345e998cebf54eb30a60afba07895b12430356baa0a9",
        "wrapper_lines": [2324, 2372],
    },
}


@cache
def _kernel(operator):
    return load(FLAGGEMS, PROVENANCE[operator], strip_registration=True)[0]


# (operator, rows, columns, first column of panel, batch). Include single-tile
# negative controls, full/partial panels and a batch sweep on identical shapes.
_LAUNCHES = {
    f"{op}_m{m}_n{n}_k{k0}_b{b}": (op, m, n, k0, b)
    for op, m, n, k0, batches in (
        ("factor", 163, 163, 160, (1,)),
        ("factor", 192, 192, 128, (128,)),
        ("factor", 192, 192, 160, (16, 256, 1024, 2048)),
        ("factor", 336, 336, 272, (64, 1024)),
        ("factor", 285, 320, 272, (128,)),
        ("power", 172, 172, 160, (1,)),
        ("power", 320, 320, 128, (64,)),
        ("power", 192, 192, 160, (16, 256, 1024, 2048)),
        ("power", 557, 557, 544, (4,)),
        ("power", 512, 512, 352, (128,)),
        ("power", 384, 384, 256, (1024,)),
    ) for b in batches
}


def cases():
    return dict.fromkeys(_LAUNCHES, "lu_pivots")


def prepare(case, seed):
    op, m, n, k0, batch = _LAUNCHES[case]
    kernel = _kernel(op)
    factor = op == "factor"
    k = min(m, n)
    # Match _blocked_lu_factor and _lu_factor_parallel in the pinned sources.
    panel = min(k - k0, 16 if factor and k > 256 else 32)
    tile = 128
    dtype = torch.float32 if factor else torch.float64
    generator = torch.Generator(device="cuda").manual_seed(seed)
    original = torch.randn(batch, m, n, device="cuda", dtype=dtype, generator=generator)
    matrix = original.clone()
    pivots = torch.arange(k, device="cuda", dtype=torch.int32).repeat(batch, 1)
    # Build an independent permutation reference in row-index space.
    perm = torch.arange(m, device="cuda").repeat(batch, 1)
    rows = torch.arange(batch, device="cuda")
    for j in range(k0, k0 + panel):
        p = torch.randint(j, m, (batch,), device="cuda", generator=generator)
        pivots[:, j] = p
        perm[:, j], perm[rows, p] = perm[rows, p], perm[:, j].clone()
    expected = original.clone()
    expected[:, :, :k0] = original[rows[:, None], perm, :k0]
    if factor:
        pivots.add_(1)
        args = (matrix, pivots, k0, m, n, k, panel, 0, k0, tile)
    else:
        args = (matrix, pivots, k0, m, n, panel, tile)
    grid = (triton.cdiv(k0, tile), batch, 1)
    indices = pivots.clone()

    def reset():
        matrix.copy_(original)
        pivots.copy_(indices)

    def validate():
        if not torch.equal(matrix, expected) or not torch.equal(pivots, indices):
            raise AssertionError(f"incorrect LU pivot application in {case}")

    return kernel, args, grid, {"num_warps": 4}, reset, validate
