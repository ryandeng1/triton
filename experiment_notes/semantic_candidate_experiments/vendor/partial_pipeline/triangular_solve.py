# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Extracted from flagos-ai/FlagGems at 3f1f896fd90f5db42d167d64fcb9691326071bc2
# src/flag_gems/ops/triangular_solve.py lines 253–419. Signature and body unchanged.
# Removed provider imports, helpers and wrappers. See provenance.json.

import math

import triton
import triton.language as tl


@triton.jit
def _panel_solve_kernel(
    A,
    B,
    X,
    COEFFICIENT,
    ORIGINAL,
    C_STRIDES: tl.constexpr,
    O_STRIDES: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
    ROWS: tl.constexpr,
    PANEL: tl.constexpr,
    COPY: tl.constexpr,
    FLAT: tl.constexpr = False,
):
    # Select wide address arithmetic at compile time, before any product.
    BATCH_COUNT: tl.constexpr = math.prod(BATCH.value)
    A_STRIDES_SPAN: tl.constexpr = N * (
        A_STRIDES.value[-2] + A_STRIDES.value[-1]
    ) + BATCH_COUNT * math.fsum(A_STRIDES.value)
    B_STRIDES_SPAN: tl.constexpr = (
        N * B_STRIDES.value[-2]
        + K * B_STRIDES.value[-1]
        + BATCH_COUNT * math.fsum(B_STRIDES.value)
    )
    C_STRIDES_SPAN: tl.constexpr = N * (
        C_STRIDES.value[-2] + C_STRIDES.value[-1]
    ) + BATCH_COUNT * math.fsum(C_STRIDES.value)
    O_STRIDES_SPAN: tl.constexpr = N * (
        O_STRIDES.value[-2] + O_STRIDES.value[-1]
    ) + BATCH_COUNT * math.fsum(O_STRIDES.value)
    INDEX64: tl.constexpr = (
        BATCH_COUNT * N * K > 2147483647
        or A_STRIDES_SPAN > 2147483647
        or B_STRIDES_SPAN > 2147483647
        or C_STRIDES_SPAN > 2147483647
        or O_STRIDES_SPAN > 2147483647
    )
    rows = tl.arange(0, ROWS)
    if INDEX64:
        rows = rows.to(tl.int64)
    if FLAT:
        width = K + tl.cdiv(N, 32) * tl.cdiv(N, 32)
        col = tl.program_id(0) % width
        batch = (tl.program_id(0) // width).to(tl.int64)
    else:
        col = tl.program_id(1)
        batch = tl.program_id(0).to(tl.int64)
    if INDEX64:
        col = col.to(tl.int64)
    remainder = batch
    a_offset = tl.full((), 0, tl.int64)
    b_offset = tl.full((), 0, tl.int64)
    c_offset = tl.full((), 0, tl.int64)
    o_offset = tl.full((), 0, tl.int64)
    for dim in tl.static_range(len(BATCH) - 1, -1, -1):
        coordinate = remainder % BATCH.value[dim]
        remainder //= BATCH.value[dim]
        a_offset += coordinate * A_STRIDES.value[dim]
        b_offset += coordinate * B_STRIDES.value[dim]
        c_offset += coordinate * C_STRIDES.value[dim]
        o_offset += coordinate * O_STRIDES.value[dim]
    A += a_offset
    B += b_offset
    solve_tiles = K
    if COPY and col >= solve_tiles:
        # Independent copy programs preserve the complete original A, including
        # its unused triangle, while solve programs compute the other output.
        tile = col - solve_tiles
        tiles = tl.cdiv(N, 32)
        cr = (tile // tiles) * 32 + tl.arange(0, 32)
        cc = (tile % tiles) * 32 + tl.arange(0, 32)
        mask = (cr[:, None] < N) & (cc[None, :] < N)
        value = tl.load(
            ORIGINAL
            + o_offset
            + cr[:, None] * O_STRIDES.value[-2]
            + cc[None, :] * O_STRIDES.value[-1],
            mask=mask,
            other=0.0,
        )
        tl.store(
            COEFFICIENT
            + c_offset
            + cr[:, None] * C_STRIDES.value[-2]
            + cc[None, :] * C_STRIDES.value[-1],
            value,
            mask,
        )
    else:
        p = tl.arange(0, PANEL)
        if INDEX64:
            p = p.to(tl.int64)
        # Remap both axes so all triangular substitutions run forward.
        rr = N - 1 - rows if UPPER else rows
        for start in range(0, N, PANEL):
            pr = start + p
            ar = N - 1 - pr if UPPER else pr
            aa = tl.load(
                A
                + ar[:, None] * A_STRIDES.value[-2]
                + ar[None, :] * A_STRIDES.value[-1],
                (pr[:, None] < N) & (pr[None, :] < N),
                other=0,
            )
            xp = tl.load(
                B + ar * B_STRIDES.value[-2] + col * B_STRIDES.value[-1],
                pr < N,
                other=0,
            )
            if start > 0:
                previous = tl.load(
                    X + batch * N * K + col * N + rr, rows < start, other=0
                )
                left = tl.load(
                    A
                    + ar[:, None] * A_STRIDES.value[-2]
                    + rr[None, :] * A_STRIDES.value[-1],
                    (pr[:, None] < N) & (rows[None, :] < start),
                    other=0,
                )
                xp = xp - tl.sum(left * previous[None, :], 1)
            if not UNIT:
                diag = tl.load(
                    A + ar * (A_STRIDES.value[-2] + A_STRIDES.value[-1]),
                    pr < N,
                    other=1,
                )
                inverses = 1.0 / diag
                regular = (
                    tl.sum(
                        (
                            (tl.abs(inverses) == float("inf"))
                            | (inverses == 0)
                            | (inverses != inverses)
                        ).to(tl.int32),
                        0,
                    )
                    == 0
                )
            for j in tl.static_range(PANEL):
                v = tl.gather(xp, tl.full((1,), j, tl.int32), 0).reshape(())
                if not UNIT:
                    if regular:
                        iv = tl.gather(inverses, tl.full((1,), j, tl.int32), 0).reshape(
                            ()
                        )
                        v = v * iv
                    else:
                        d = tl.sum(
                            tl.where((p[:, None] == j) & (p[None, :] == j), aa, 0), 0
                        )
                        d = tl.sum(d, 0)
                        v = v / tl.where(start + j < N, d, 1)
                av = tl.gather(aa, tl.full((PANEL, 1), j, tl.int32), 1).reshape(
                    (PANEL,)
                )
                xp = tl.where(p > j, xp - av * v, xp)
                xp = tl.where(p == j, v, xp)
            tl.store(X + batch * N * K + col * N + ar, xp, pr < N)
            tl.debug_barrier()
