"""Held-out FP32 launches for the pinned FlagGems RWKV key fusion kernel."""

import torch
import triton

from vendor.partial_pipeline.rwkv_ka_fusion import rwkv_ka_fusion_kernel

# Vary grid size at a fixed head width, then repeat two grids at twice the width.
# The provider masks the whole channel range, so use power-of-two head widths
# to keep adjacent heads and programs disjoint.
CASES = {
    f"rwkv_t{t}_h32_n{n}": (t, 32, n)
    for n, tokens in ((64, (1, 256, 1024, 2048, 4096)), (128, (256, 4096)))
    for t in tokens
}
PAD, GUARD = 128, -123.25


def prepare(case, seed):
    """Return the JIT kernel, positional arguments, grid and a post-launch check."""
    t, h, n = CASES[case]
    c = h * n
    generator = torch.Generator(device="cuda").manual_seed(seed)
    buffers = []

    def allocate(rows):
        buf = torch.full((rows * c + 2 * PAD,), GUARD, dtype=torch.float32, device="cuda")
        buffers.append(buf)
        return buf[PAD:-PAD].view(rows, c)

    inputs = (allocate(t), allocate(1).view(c), allocate(t), allocate(1).view(c))
    for tensor in inputs:
        tensor.normal_(generator=generator)
    originals = tuple(x.clone() for x in inputs)
    k, kk, a, ka = originals
    kt = (k * kk).view(t, h, n)
    okk = (kt / torch.sqrt(kt.square().sum(dim=-1, keepdim=True) + 1e-12)).view(t, c)
    reference = (k * (1 + (a - 1) * ka), okk, okk * a)
    outputs = tuple(allocate(t).fill_(float("nan")) for _ in range(3))
    args = (*inputs, *outputs, t, c, h, n, triton.next_power_of_2(n), c)

    def validate():
        for buf in buffers:
            assert (buf[:PAD] == GUARD).all() and (buf[-PAD:] == GUARD).all()
        for actual, original in zip(inputs, originals):
            assert torch.equal(actual.view(torch.int32), original.view(torch.int32))
        errors = []
        for actual, expected in zip(outputs, reference):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
            errors.append((actual - expected).abs().max().item())
        return max(errors)

    return rwkv_ka_fusion_kernel, args, (t, 1, 1), validate
