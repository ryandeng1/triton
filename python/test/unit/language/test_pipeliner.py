# End-to-end tests to check the correctness of the pipeliner

import pytest
import torch
import triton
import triton.language as tl

from triton._internal_testing import is_cuda, is_hopper_or_newer, is_hip_cdna, is_hip_cdna2, is_hip, is_hip_cdna5


def check_capabilities():
    if is_cuda():
        cc = torch.cuda.get_device_capability()
        if cc[0] < 8:
            pytest.skip("CUDA 8.0+ required")


def _compile_pipeline_contract(kernel, args, grid, attributes, **options):
    baseline = kernel.warmup(*args, grid=grid, **options)
    attrs = {key: list(value) for key, value in baseline.src.attrs.items()}
    for key, value in attributes.items():
        attrs.setdefault(key, []).extend(value)
    source = type(baseline.src)(baseline.src.fn, baseline.src.signature, constexprs=baseline.src.constants, attrs=attrs)
    return triton.compile(source, target=baseline.metadata.target, options=options)


@triton.jit
def matmul_kernel(  #
        a_ptr, scale_ptr, b_ptr, output_ptr,  #
        M, N, K_MXFP,  # K_MXFP is the number of mxfp vectors in a row of a. Otherwise it's just K
        stride_am, stride_ak,  #
        stride_sm, stride_sk,  #
        stride_bk, stride_bn,  #
        stride_cm, stride_cn,  #
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  #
        NUM_STAGES: tl.constexpr, a_type: tl.constexpr, b_type: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    IS_SCALED: tl.constexpr = a_type is not None and b_type is not None
    DIV_FACTOR: tl.constexpr = 2 if IS_SCALED and a_type == "e2m1" else 1
    # We pass K_MXFP to make explicit that KB is multiple of 32 and KA is multiple of 16 or 32
    # for the pipeliner divisibility condition
    KA = K_MXFP if not IS_SCALED else K_MXFP * (32 // DIV_FACTOR)
    KB = K_MXFP if not IS_SCALED else K_MXFP * 32
    BLOCK_AK: tl.constexpr = BLOCK_K // DIV_FACTOR
    offs_k = tl.arange(0, BLOCK_K)
    offs_ak = tl.arange(0, BLOCK_AK)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_ak[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    if IS_SCALED:
        BLOCK_SK: tl.constexpr = BLOCK_K // 32
        offs_sk = tl.arange(0, BLOCK_SK)
        scale_ptrs = scale_ptr + (offs_am[:, None] * stride_sm + offs_sk[None, :] * stride_sk)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(KB, BLOCK_K), num_stages=NUM_STAGES):
        mask_a = (offs_am[:, None] < M) & (offs_ak[None, :] + k * BLOCK_AK < KA)
        mask_b = ((offs_k[:, None] + k * BLOCK_K) < KB) & (offs_bn[None, :] < N)
        a = tl.load(a_ptrs, mask=mask_a, other=0)
        b = tl.load(b_ptrs, mask=mask_b, other=0)
        if IS_SCALED:
            # Adapted scale indexing and dot_scaled operation
            mask_scale = (offs_am[:, None] < M) & (offs_sk[None, :] + k * BLOCK_SK < K_MXFP)
            a_scale = tl.load(scale_ptrs, mask=mask_scale, other=0)
            accumulator = tl.dot_scaled(a, a_scale, a_type, b, None, b_type, acc=accumulator)
        else:
            accumulator = tl.dot(a, b, acc=accumulator)
        a_ptrs += BLOCK_AK * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        if IS_SCALED:
            scale_ptrs += BLOCK_SK * stride_sk
    OUT_DTYPE = tl.bfloat16 if IS_SCALED else tl.float16
    accumulator = accumulator.to(OUT_DTYPE)
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_c = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    output_ptrs = output_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(output_ptrs, accumulator, mask=mask_c)


@triton.jit
def matmul_kernel_tma(  #
        a_ptr, b_ptr, output_ptr,  #
        M, N, K,  #
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,  #
        NUM_STAGES: tl.constexpr):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = (pid_m * BLOCK_M) % M
    offs_bn = (pid_n * BLOCK_N) % N
    offs_am = tl.multiple_of(offs_am, BLOCK_M)
    offs_bn = tl.multiple_of(offs_bn, BLOCK_N)
    offs_k = 0
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES):
        a = a_ptr.load([offs_am, offs_k])
        b = b_ptr.load([offs_k, offs_bn])
        accumulator = tl.dot(a, b, acc=accumulator)
        offs_k += BLOCK_K
    accumulator = accumulator.to(tl.float16)
    output_ptr.store([offs_am, offs_bn], accumulator)


@triton.jit
def vecadd_kernel(a_ptr, b_ptr, output_ptr, n_elements, num_blocks, BLOCK_SIZE: tl.constexpr, NUM_STAGES: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE * num_blocks
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    for _ in tl.range(0, num_blocks, num_stages=NUM_STAGES):
        mask = offsets < n_elements
        x = tl.load(a_ptr + offsets, mask=mask)
        y = tl.load(b_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)
        offsets += BLOCK_SIZE


@triton.jit
def small_tma_load_kernel(input_desc, output_ptr, N: tl.constexpr):
    offsets = tl.arange(0, 4)
    for block_start in tl.range(0, N, 4, num_stages=3):
        value = input_desc.load([block_start])
        tl.store(output_ptr + block_start + offsets, value)


@triton.jit
def mxfp_to_bf16_kernel(
    x_ptr,
    scale_ptr,
    mxfp_ptr,
    N,
    e_bits: tl.constexpr,
    m_bits: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # x.shape ==     (N, 32) for fp8 or (N, 16) for fp4
    # scale.shape == (N,)
    # out.shape   == (N, 32)
    is_fp8: tl.constexpr = e_bits + m_bits == 7
    # fp8: BLOCK_SIZE -> BLOCK_SIZE // 32, 32
    # fp4: BLOCK_SIZE // 2 -> BLOCK_SIZE // 32 , 16
    PARALLEL_DIM: tl.constexpr = BLOCK_SIZE // 32
    LAST_DIM: tl.constexpr = 32 if is_fp8 else 16
    LOAD_SIZE: tl.constexpr = LAST_DIM * PARALLEL_DIM

    offsets = (tl.program_id(0) * LOAD_SIZE + tl.arange(0, PARALLEL_DIM)[:, None] * LAST_DIM +
               tl.arange(0, LAST_DIM)[None, :])
    x = tl.load(x_ptr + offsets, mask=offsets < N * LAST_DIM)

    offsets = tl.program_id(0) * PARALLEL_DIM + tl.arange(0, PARALLEL_DIM)[:, None]
    scale = tl.load(scale_ptr + offsets, mask=offsets < N)
    tl.static_assert(scale.dtype == tl.uint8)
    tl.static_assert(x.dtype == tl.uint8)

    scale_bf16 = tl.maximum(scale.to(tl.uint16) << 7, 0x0040).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    if is_fp8:
        if e_bits == 5 and m_bits == 2:
            x_f8 = x.to(tl.float8e5, bitcast=True)
            x_bf16 = x_f8.to(tl.bfloat16)
            # Preserve infs and nans. FIXME Fp8E5M2_to_Bf16 doesn't preserve them!
            non_finite_mask: tl.constexpr = ((1 << e_bits) - 1) << m_bits
            non_finite_mask_bf16: tl.constexpr = ((1 << 8) - 1) << 7
            x_bf16 = tl.where(
                x & non_finite_mask == non_finite_mask,
                (x_bf16.to(tl.uint16, bitcast=True) | non_finite_mask_bf16).to(tl.bfloat16, bitcast=True),
                x_bf16,
            )
        else:
            tl.static_assert(e_bits == 4 and m_bits == 3)
            x_f8 = x.to(tl.float8e4nv, bitcast=True)
            x_bf16 = x_f8.to(tl.bfloat16)
    else:
        # e2m1
        em0 = x & 0x7
        em1 = x & 0x70
        x0 = (em0.to(tl.uint16) << 2 + 4) | ((x & 0x8).to(tl.uint16) << 8 + 4)
        x1 = (em1.to(tl.uint16) << (2)) | ((x & 0x80).to(tl.uint16) << (8))
        # Three cases:
        # 1) x is normal and non-zero: Correct bias
        x0 = tl.where((em0 & 0x6) != 0, x0 + ((127 - 1) << 7), x0)
        x1 = tl.where((em1 & 0x60) != 0, x1 + ((127 - 1) << 7), x1)
        # 2) x is subnormal (x == 0bs001 where s is the sign): Map to +-0.5 in bf16
        x0 = tl.where(em0 == 0x1, 16128 | (x0 & 0x8000), x0)
        x1 = tl.where(em1 == 0x10, 16128 | (x1 & 0x8000), x1)
        # 3) x is zero, do nothing
        x_bf16 = tl.interleave(x0, x1).to(tl.bfloat16, bitcast=True)
    # Multiplication preserves infs and NaNs in x_bf16
    mxfp = x_bf16 * scale_bf16
    # If scale is NaN, we encode it as an bf16 inf, so we need to correct for that
    mxfp = tl.where(scale == 0xFF, float("nan"), mxfp)

    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(mxfp_ptr + offsets, tl.ravel(mxfp), mask=offsets < N * 32)


def dot_scale_ref(x, scale, y, type_x, type_y):
    e_bits, m_bits = {"e2m1": (2, 1), "e4m3": (4, 3), "e5m2": (5, 2)}[type_x]
    type_fp8_y = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2, "bf16": torch.bfloat16}[type_y]

    out_dtype = torch.bfloat16

    x = x.contiguous()
    x_upcast = x.new_empty(scale.shape[:-1] + (32 * scale.shape[-1], ), dtype=out_dtype)

    N = x_upcast.numel()
    BLOCK_SIZE = 512
    grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE, )
    mxfp_to_bf16_kernel[grid](x, scale, x_upcast, scale.numel(), e_bits, m_bits, BLOCK_SIZE, num_warps=4)
    y_upcast = y if type_y == "bf16" else y.view(type_fp8_y).to(out_dtype)
    assert x_upcast.dtype == out_dtype
    assert y_upcast.dtype == out_dtype

    class AccumulateInFp32:

        def __enter__(self):
            self.prev_value = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        def __exit__(self, exc_type, exc_val, exc_tb):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = self.prev_value

    with AccumulateInFp32():
        return torch.matmul(x_upcast, y_upcast)


@pytest.mark.parametrize("scale", [True, False])
def test_pipeline_matmul(scale, device):
    check_capabilities()
    if scale and not (is_cuda() or is_hip_cdna()):
        pytest.skip("NYI: scale_dot just implemented in CUDA/HIP")
    M, N, K = 512, 512, 128
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    NUM_STAGES = 4 if is_cuda() else 2

    if scale:
        # Large enough tile to let our heuristics to pipeline small tensor kick in
        # for the scales
        BLOCK_M = 256
        BLOCK_K = 128
        K = BLOCK_K * NUM_STAGES
        a_type = "e2m1"
        DIV_FACTOR = 2 if a_type == "e2m1" else 1
        a = torch.randint(256, (M, K // DIV_FACTOR), device=device, dtype=torch.uint8)
        # Sample small-ish scales to avoid overflow
        scale_a = torch.randint(74, (M, K // 32), device=device, dtype=torch.uint8)
        # Use e5m2 for Ampere, as it does not support fp_to_fp conversions for fp8e4m3
        # Use bf16 for Hopper as the rhs must come from shmem
        b_type = "bf16" if is_hopper_or_newer() else "e5m2"
        if b_type == "bf16":
            b = torch.randn((K, N), device=device, dtype=torch.bfloat16)
        else:
            b = torch.randint(256, (K, N), device=device, dtype=torch.uint8)
            # e5m2 has too many non-finite values when sampled uniformly (1 / 32) and
            # Fp8E5M2_to_Bf16 doesn't preserve NaNs (fixme)
            finite = torch.arange(K * N, device=device, dtype=torch.uint8).reshape(K, N) % 0x7C
            b = torch.where(b & 0x7C == 0x7C, finite | (0x80 & b), b)
        output = torch.empty((M, N), dtype=torch.bfloat16, device=device)
    else:
        a = torch.randn(M, K, device=device, dtype=torch.float16)
        b = torch.randn(K, N, device=device, dtype=torch.float16)
        scale_a = None
        a_type, b_type = None, None
        output = torch.empty((M, N), dtype=torch.float16, device=device)
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N), 1)
    use_tma = not scale and is_hopper_or_newer()

    if use_tma:
        from triton.tools.tensor_descriptor import TensorDescriptor
        a_tma = TensorDescriptor.from_tensor(a, block_shape=[BLOCK_M, BLOCK_K])
        b_tma = TensorDescriptor.from_tensor(b, block_shape=[BLOCK_K, BLOCK_N])
        output_tma = TensorDescriptor.from_tensor(output, block_shape=[BLOCK_M, BLOCK_N])
        handler = matmul_kernel_tma[grid](a_tma, b_tma, output_tma, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K,
                                          NUM_STAGES=NUM_STAGES)
    else:
        # Pass K_MXFP to make explicit that KB is multiple of 32 and KA is multiple of 16 or 32º
        if scale:
            K = scale_a.shape[-1]
        stride_sm, stride_sk = scale_a.stride() if scale else (0, 0)
        handler = matmul_kernel[grid](a, scale_a, b, output, M, N, K, a.stride(0), a.stride(1), stride_sm, stride_sk,
                                      b.stride(0), b.stride(1), output.stride(0), output.stride(1), BLOCK_M, BLOCK_N,
                                      BLOCK_K, NUM_STAGES=NUM_STAGES, a_type=a_type, b_type=b_type)
    if scale:
        ref_out = dot_scale_ref(a, scale_a, b, a_type, b_type)
    else:
        ref_out = torch.matmul(a, b)
    # Bigger tolerance for AMD CDNA2 devices.
    # CDNA2 devices use reduced precision fp16 and bf16 and flush input and
    # output denormal values to zero. Detailed info is at: https://pytorch.org/docs/stable/notes/numerical_accuracy.html#reduced-precision-fp16-and-bf16-gemms-and-convolutions-on-amd-instinct-mi200-devices
    atol = 1e-2 if is_hip_cdna2() or scale else None
    rtol = 1e-2 if is_hip_cdna2() or scale else None
    torch.testing.assert_close(ref_out, output, atol=atol, rtol=rtol, equal_nan=scale)
    if is_cuda():
        ttgir = handler.asm["ttgir"]
        if use_tma:
            assert ttgir.count("ttng.async_tma_copy_global_to_local") != 0, "async tma copy not found"
            assert ttgir.count(f"num = {NUM_STAGES} : i32") == 0, "num_stages not match"
            assert ttgir.count("ttng.barrier_expect") != 0, "barrier_expect not found"
            assert ttgir.count("ttng.wait_barrier") != 0, "wait_barrier not found"

            if torch.cuda.get_device_capability()[0] == 9:
                # a_tma, b_tma, output_tma, barriar_tma
                assert ttgir.count("ttg.local_alloc") == 4, "alloc number not match"
                assert ttgir.count("ttng.warp_group_dot") != 0, "warp_group_dot not found"
            elif torch.cuda.get_device_capability()[0] == 10:
                # a_tma, b_tma, output_tma, barriar_tma, barriar_mma
                assert ttgir.count("ttg.local_alloc") == 5, "alloc number not match"
                assert ttgir.count("ttng.tc_gen5_mma") != 0, "warp_group_dot not found"
        else:
            # 1. check async
            assert ttgir.count("ttg.async_copy_global_to_local") != 0, "async copy not found"
            # 2. check sync point
            assert ttgir.count("num = 0 : i32") == 1, "only one sync point for the loads after the loop"
            # 3. check alloc
            if torch.cuda.get_device_capability()[0] == 10:
                if scale:
                    # A, B, scale, decomposed A shmem
                    count = 4
                else:
                    # A, B, MMA barrier
                    count = 3
                assert ttgir.count("ttg.local_alloc") == count, "alloc number not match"
            else:
                assert ttgir.count("ttg.local_alloc") == (3 if scale else 2), "alloc number not match"

            # 4. check dot
            cc = torch.cuda.get_device_capability()
            if cc[0] == 9:
                assert ttgir.count("ttng.warp_group_dot") != 0, "warp_group_dot not found"
            elif cc[0] < 9:
                assert ttgir.count("ttg.dot") != 0, "dot not found"


def test_tma_load_unaligned_stage_size(device):
    if not is_cuda() or not is_hopper_or_newer():
        pytest.skip("TMA requires Hopper or newer")

    from triton.tools.tensor_descriptor import TensorDescriptor

    inp = torch.arange(12, dtype=torch.float32, device=device)
    output = torch.empty_like(inp)
    desc = TensorDescriptor.from_tensor(inp, block_shape=[4])
    kernel = small_tma_load_kernel[(1, )](desc, output, inp.numel())

    torch.testing.assert_close(output, inp)
    ttgir = kernel.asm["ttgir"]
    assert "ttng.async_tma_copy_global_to_local" in ttgir
    assert "ttg.local_alloc : () -> !ttg.memdesc<4xf32" in ttgir
    assert "ttg.local_alloc : () -> !ttg.memdesc<3x4xf32" not in ttgir


def test_pipeline_vecadd(device):
    check_capabilities()
    SIZE = 4096
    NUM_BLOCKS = 4
    BLOCK_SIZE = 256
    NUM_STAGES = 3
    a = torch.randn(SIZE, dtype=torch.float16, device=device)
    b = torch.randn(SIZE, dtype=torch.float16, device=device)
    output = torch.empty(SIZE, dtype=torch.float16, device=device)
    grid = (triton.cdiv(SIZE, NUM_BLOCKS * BLOCK_SIZE), 1)
    args = (a, b, output, SIZE, NUM_BLOCKS, BLOCK_SIZE, NUM_STAGES)
    if is_cuda():
        # The host allocates these tensors independently. The two inputs may
        # share an alias group, but neither overlaps the output's footprint.
        attributes = {(i, ): [("tt.experimental_alias_group", 0 if i < 2 else 1)] for i in range(3)}
        handler = _compile_pipeline_contract(vecadd_kernel, args, grid, attributes, num_warps=4,
                                             num_stages=NUM_STAGES)
        handler[(grid[0], 1, 1)](*args)
    else:
        handler = vecadd_kernel[grid](*args)
    ref_out = a + b
    torch.testing.assert_close(ref_out, output)
    if is_cuda():
        ttgir = handler.asm["ttgir"]
        # 1. check number of stages
        assert ttgir.count("ttg.async_copy_global_to_local") / 2 == NUM_STAGES, "num_stages not match"
        # 2. check alloc
        assert ttgir.count("ttg.local_alloc") == 2, "alloc number not match"


@triton.jit(do_not_specialize=["T", "N"])
def _pipeline_global_recurrence(X, T, N, BLOCK: tl.constexpr, STAGES: tl.constexpr, CARRIED: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    if CARRIED:
        read = X + cols
        write = X + BLOCK + cols
        for _ in tl.range(0, T, num_stages=STAGES):
            value = tl.load(read, mask=mask, other=0)
            tl.store(write, value + 1, mask=mask)
            read += BLOCK
            write += BLOCK
    else:
        for t in tl.range(0, T, num_stages=STAGES):
            value = tl.load(X + t * BLOCK + cols, mask=mask, other=0)
            tl.store(X + (t + 1) * BLOCK + cols, value + 1, mask=mask)


@pytest.mark.parametrize("stages", [1, 2, 3, 4])
@pytest.mark.parametrize("trips", [0, 1, 2, 17])
@pytest.mark.parametrize("carried", [False, True])
def test_pipeline_global_recurrence_preserves_iteration_order(device, stages, trips, carried):
    if not is_cuda():
        pytest.skip("NVIDIA global-memory pipeline dependence guard")
    check_capabilities()
    block, width = 128, 93
    storage = torch.full((trips + 3, block), -1000., dtype=torch.float32, device=device)
    value = storage[1:-1]
    value[0].copy_(torch.arange(block, dtype=torch.float32, device=device))
    expected = storage.clone()
    for row in range(1, trips + 1):
        expected[row + 1, :width] = expected[row, :width] + 1
    kernel = _pipeline_global_recurrence[(1, )](value, trips, width, block, stages, carried, num_warps=4,
                                               num_stages=1)
    # One CTA owns all columns. Every access is an ordinary tensor access with
    # a sequential dependence; masked columns and the surrounding rows survive.
    assert torch.equal(storage, expected)
    assert "ttg.async_copy_global_to_local" not in kernel.asm["ttgir"]


@triton.jit
def _drf_prefetch_mixed(X, State, steps, ROWS: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    base = tl.program_id(0) * ROWS
    tile = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    dst = State + (base + tile) * BLOCK + cols
    for i in range(steps):
        src = X + (base + i) * BLOCK + cols
        if MODE == "mask":
            x = tl.load(src, cols % 2 == tile, other=0.)
        else:
            x = tl.load(src, volatile=MODE == "volatile")
        old = tl.load(dst)
        tl.store(dst, old + x)
        if MODE == "barrier":
            tl.debug_barrier()
        if MODE == "atomic":
            tl.atomic_add(State + (base + ROWS - 1) * BLOCK + tile, 1.)


def _check_drf_prefetch(kernel, shared_body, selected, total, trips):
    facts = dict(axis=1, program_axis=1, begin=0, end=2**31 - 1, trips=trips, loads=selected)
    if trips == -1:
        facts.update(upper_arg=2, step=1)
    assert kernel.metadata.drf_prefetch == facts
    before, *loops = kernel.asm["ttgir"].split("scf.for")
    assert "tt.get_num_programs y" in before and "scf.if" in before and before.count("tt.load") == selected
    assert len(loops) == (1 if shared_body else 2)
    body = loops[0]
    assert "iter_args" in body and "scf.if" in body and "tt.store" in body
    if shared_body:
        # The lookahead and the original-position fallback both need guards.
        assert body.count("scf.if") >= 2 and body.count("tt.load") == selected + total
    else:
        assert body.count("tt.load") == total
        assert "iter_args" not in loops[1] and loops[1].count("tt.load") == total and "tt.store" in loops[1]


@pytest.mark.parametrize("shared_body", [False, True])
@pytest.mark.parametrize("mode", ["plain", "barrier", "mask", "volatile", "atomic"])
def test_drf_prefetch_mixed_recurrence(device, mode, shared_body):
    if not is_cuda():
        pytest.skip("NVIDIA replicated-read prefetch")
    check_capabilities()
    batches, steps, width = 3, 5, 128
    x = torch.arange(batches * steps * width, device=device, dtype=torch.float32).view(batches, steps, width)
    state = torch.full_like(x, 3.)
    expected = state.clone()
    update = x.sum(1, keepdim=True)
    if mode == "mask":
        # The pointer is replicated but each active lane has just one reader.
        update = update * (torch.arange(width, device=device) % 2 == torch.arange(2, device=device)[:, None])
    expected[:, :2] += update
    if mode == "atomic":
        expected[:, -1, :2] += steps
    args = (steps, width, mode)
    kernel = _drf_prefetch_mixed[(batches, 2)](x, state, steps, *args, num_stages=1, enable_drf_prefetch=True,
                                              drf_prefetch_shared_body=shared_body)
    assert torch.equal(state, expected)
    ir = kernel.asm["ttgir"]
    if mode in ("mask", "volatile", "atomic"):
        assert "iter_args" not in ir and "tt.get_num_programs" not in ir
        assert getattr(kernel.metadata, "drf_prefetch", None) is None
        return

    # Only the advancing X load may move ahead. The state update stays ordered.
    _check_drf_prefetch(kernel, shared_body, selected=1, total=2, trips=-1)

    # One trip takes the fallback even with a second reader.
    state.fill_(3.)
    kernel[(batches, 2, 1)](x, state, 1, *args)
    assert torch.all(state[:, :2] == 3. + x[:, :1]) and torch.all(state[:, 2:] == 3.)

    # Reuse the binary with only one reader per batch. Iteration 0 writes
    # X[batch, 1], so iteration 1 must see that updated row through both pointers.
    expected = x.clone()
    for i in range(steps):
        expected[:, 1] += expected[:, i]
    kernel[(batches, 1, 1)](x, x[:, 1:], steps, *args)
    assert torch.equal(x, expected)
    empty = torch.empty(0, device=device)
    kernel[(batches, 2, 1)](empty, empty, 0, *args)
    torch.cuda.synchronize()


@triton.jit
def _drf_prefetch_carried(X, State, Out, steps, BLOCK: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    dst = State + pid * BLOCK + cols
    acc = tl.full((BLOCK, ), 1., tl.float32)
    for j in range(steps):
        acc += tl.load(dst, volatile=MODE == "volatile") + j
    last = tl.full((BLOCK, ), -1., tl.float32)
    src = X + cols
    for i in range(steps):
        if MODE == "pointer":
            x = tl.load(src)
            src += BLOCK
        else:
            x = tl.load(X + i * BLOCK + cols)
        old = tl.load(dst)
        acc += old + x
        last = x
        tl.store(dst, old + acc)
    tl.store(Out + 2 * pid * BLOCK + cols, acc)
    tl.store(Out + (2 * pid + 1) * BLOCK + cols, last)


@pytest.mark.parametrize("shared_body", [False, True])
@pytest.mark.parametrize("mode", ["index", "pointer", "volatile"])
def test_drf_prefetch_carried(device, shared_body, mode):
    if not is_cuda():
        pytest.skip("NVIDIA replicated-read prefetch")
    check_capabilities()
    steps, width = 5, 128
    x = torch.arange(steps * width, device=device, dtype=torch.float32).view(steps, width)
    state = torch.empty_like(x[:2])
    out = torch.empty((2, 2, width), device=device)
    kernel = _drf_prefetch_carried.warmup(x, state, out, steps, width, mode, grid=(2, ), num_stages=1,
                                         enable_drf_prefetch=True, drf_prefetch_shared_body=shared_body)
    facts = getattr(kernel.metadata, "drf_prefetch", None)
    if mode == "volatile":
        # An effect in a sibling still disqualifies the entire entry point.
        assert facts is None
    else:
        assert facts["axis"] == 0 and facts["loads"] == 1 and facts["upper_arg"] == 3

    for peers, n in ((2, steps), (2, 1), (2, 0), (1, steps)):
        # With a singleton grid, iteration 1 must see the row written by
        # iteration 0. Keep both the updated state and the last read live.
        state.fill_(2.)
        out.fill_(float("nan"))
        expected_x = x.clone()
        expected = state.clone() if peers == 2 else expected_x[1:2]
        acc = torch.ones_like(expected)
        last = torch.full_like(expected, -1.)
        for j in range(n):
            acc += expected + j
        for i in range(n):
            last[:] = expected_x[i]
            acc += expected + last
            expected += acc
        dst = state if peers == 2 else x[1:2]
        kernel[(peers, 1, 1)](x, dst, out, n, width, mode)
        assert torch.equal(x, expected_x) and torch.equal(dst, expected)
        assert torch.equal(out[:peers, 0], acc) and torch.equal(out[:peers, 1], last)


@triton.jit
def _drf_prefetch_shifted(X, State, N: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    base = tl.program_id(1) * (N + 1) * BLOCK
    for i in range(N):
        x = tl.load(X + i * BLOCK + cols, cols < i + 1, other=4.)
        scale = tl.load(X + i + 1)
        ptr = State + base + i * BLOCK + cols
        y = tl.load(ptr)
        tl.store(ptr + BLOCK, y + x * scale)
        tl.debug_barrier()


@pytest.mark.parametrize("shared_body", [False, True])
@pytest.mark.parametrize("budget", [0, 2])
def test_drf_prefetch_shifted_state(device, budget, shared_body):
    if not is_cuda():
        pytest.skip("NVIDIA replicated-read prefetch")
    check_capabilities()
    # Every input advances, but each program consumes its own previous store.
    # With one warp the vector costs four registers per thread, the scalar one.
    n, width = 5, 128
    x = torch.arange(n * width, device=device, dtype=torch.float32).view(n, width)
    state = torch.full((3, n + 1, width), -1., device=device)
    state[:, 0] = torch.arange(3, device=device)[:, None]
    expected = state.clone()
    for i in range(n):
        row = torch.where(torch.arange(width, device=device) <= i, x[i], 4.)
        expected[:, i + 1] = expected[:, i] + row * x[0, i + 1]
    kernel = _drf_prefetch_shifted[(1, 3)](x, state, n, width, num_warps=1, num_stages=1, enable_drf_prefetch=True,
                                          drf_prefetch_max_regs=budget, drf_prefetch_shared_body=shared_body)
    assert torch.equal(state, expected)
    _check_drf_prefetch(kernel, shared_body, selected=1 if budget else 2, total=3, trips=n)


@triton.jit
def _drf_prefetch_intervening_store(X, Y, Scratch, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    base = tl.program_id(1) * N * BLOCK
    cols = tl.arange(0, BLOCK)
    for i in range(N):
        offsets = i * BLOCK + cols
        x = tl.load(X + offsets)
        tl.store(Scratch + base + offsets, x + 1.)
        y = tl.load(Y + offsets)
        dst = Out + base + offsets
        tl.store(dst, tl.load(dst) + y)


@pytest.mark.parametrize("shared_body", [False, True])
def test_drf_prefetch_preserves_intervening_store(device, shared_body):
    if not is_cuda():
        pytest.skip("NVIDIA replicated-read prefetch")
    check_capabilities()
    n, width = 5, 128
    x = torch.arange(n * width, device=device, dtype=torch.float32).view(n, width)
    y = torch.full_like(x, 7.)
    scratch = torch.empty((2, n, width), device=device)
    out = torch.full_like(scratch, 3.)
    kernel = _drf_prefetch_intervening_store[(1, 2)](x, y, scratch, out, n, width, num_stages=1,
                                                     enable_drf_prefetch=True, drf_prefetch_shared_body=shared_body)
    assert torch.all(scratch == x + 1.) and torch.all(out == 10.)
    _check_drf_prefetch(kernel, shared_body, selected=2, total=3, trips=n)
    if shared_body:
        between_stores = kernel.asm["ttgir"].split("tt.store")[1]
        assert "scf.if" in between_stores and between_stores.count("tt.load") == 2

    # With one program, both candidate loads can alias the intervening store.
    # The first must see the old row and the second must see the new one.
    original = x.clone()
    out.fill_(3.)
    kernel[(1, 1, 1)](x, x, x, out, n, width)
    assert torch.equal(x, original + 1.) and torch.equal(out[0], original + 4.)
    assert torch.all(out[1] == 3.)


@triton.jit
def _drf_prefetch_branch(X, State, MODE: tl.constexpr):
    x, y = tl.program_id(0), tl.program_id(1)
    batch = y if MODE == "peer_prefix" else x
    if MODE == "batch_suffix":
        active = x >= 2
    elif MODE == "even_batches":
        active = x % 2 == 0
    else:
        active = x < 3
    cols = tl.arange(0, 128)
    dst = State + (x * 5 + y) * 128 + cols
    if active:
        for i in range(0, 7, 2):
            value = tl.load(X + (batch * 7 + i) * 128 + cols)
            tl.store(dst, tl.load(dst) + value)


@pytest.mark.parametrize("mode, axis, begin, end", [
    ("peer_prefix", 0, 0, 3),
    ("batch_prefix", 1, 0, 3),
    ("batch_suffix", 1, 2, 2**31 - 1),
    ("even_batches", 1, None, None),
])
def test_drf_prefetch_participation_metadata(device, mode, axis, begin, end):
    if not is_cuda():
        pytest.skip("NVIDIA replicated-read prefetch")
    check_capabilities()
    x = torch.arange(5 * 7 * 128, device=device, dtype=torch.float32).view(5, 7, 128)
    state = torch.full((5, 5, 128), -1., device=device)
    expected = state.clone()
    updates = x[:, ::2].sum(1)
    for pid in range(5):
        active = pid % 2 == 0 if begin is None else begin <= pid < end
        if active:
            expected[pid] += updates if axis == 0 else updates[pid]
    kernel = _drf_prefetch_branch[(5, 5)](x, state, mode, num_stages=1, enable_drf_prefetch=True)
    assert torch.equal(state, expected)
    ir = kernel.asm["ttgir"]
    assert f"tt.get_num_programs {'xy'[axis]}" in ir and "iter_args" in ir
    if begin is None:
        # The predicate agrees across Y peers, but even X IDs are not one interval.
        assert getattr(kernel.metadata, "drf_prefetch", None) is None
    else:
        assert kernel.metadata.drf_prefetch == dict(axis=axis, program_axis=0, begin=begin, end=end, trips=4, loads=1)


def test_drf_prefetch_selection_reuses_binaries_across_grids(device):
    from triton.experimental.semantic_contracts.native import compile_drf_prefetch

    if not is_cuda():
        pytest.skip("NVIDIA prefetch selection")
    check_capabilities()
    x = torch.arange(5 * 128, device=device, dtype=torch.float32).view(5, 128)
    state = torch.zeros_like(x)
    args = (x, state, 5, 5, 128, "plain")
    plan = compile_drf_prefetch(_drf_prefetch_mixed, args, grid=(1, 2), options={"num_stages": 1})
    assert torch.all(state == 0)
    info = plan.report()
    assert info["selected"] in ("prefetch", "shared") and info["trips"] == 5
    assert info["participants"] == 2 and info["lookahead_loads"] == 8
    assert plan.report((1, 1))["selected"] == "base"
    plan(*args)
    assert torch.all(state[:2] == x.sum(0)) and torch.all(state[2:] == 0)
    # A different grid must recompute the choice. Keep the shape and
    # alignment of State while making it alias a later input row.
    expected = x.clone()
    for i in range(5):
        expected[1] += expected[i]
    storage = torch.zeros((6, 128), dtype=x.dtype, device=device)
    storage[:5].copy_(x)
    plan(storage[:5], storage[1:], *args[2:], grid=(1, 1))
    assert torch.equal(storage[:5], expected)
    with pytest.raises(ValueError, match="scalar arguments"):
        plan(x, state, 4, *args[3:])
    with pytest.raises(ValueError, match="grid"):
        plan(*args, grid=(0, 2))
    with pytest.raises(ValueError, match="single-CTA"):
        compile_drf_prefetch(_drf_prefetch_mixed, args, grid=(1, 2), options={"launch_cooperative_grid": True})


def test_drf_prefetch_selection_unknown_branch_keeps_baseline(device):
    from triton.experimental.semantic_contracts.native import compile_drf_prefetch

    if not is_cuda():
        pytest.skip("NVIDIA prefetch selection")
    check_capabilities()
    x = torch.ones((5, 7, 128), device=device)
    state = torch.zeros((5, 5, 128), device=device)
    args = (x, state, "even_batches")
    plan = compile_drf_prefetch(_drf_prefetch_branch, args, grid=(5, 5), options={"num_stages": 1})
    assert plan.report()["selected"] == "base" and plan.report()["participants"] is None
    plan(*args)
    assert torch.all(state[::2] == 4.) and torch.all(state[1::2] == 0.)


@triton.jit(do_not_specialize=["T", "N"])
def _pipeline_contract_copy(Input, Output, T, N, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    read = Input + cols
    write = Output + cols
    for _ in range(T):
        value = tl.load(read, mask=cols < N, other=0)
        tl.store(write, value + 1, mask=cols < N)
        read += BLOCK
        write += BLOCK


@triton.jit(do_not_specialize=["T", "N"])
def _pipeline_contract_copy_explicit(Input, Output, T, N, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    read = Input + cols
    write = Output + cols
    for _ in tl.range(0, T, num_stages=3):
        value = tl.load(read, mask=cols < N, other=0)
        tl.store(write, value + 1, mask=cols < N)
        read += BLOCK
        write += BLOCK


@pytest.mark.parametrize("contract", ["missing", "same_group", "distinct", "immutable"])
@pytest.mark.parametrize("pipeline", ["explicit3", "auto2", "auto3"])
@pytest.mark.parametrize("trips", [0, 3])
def test_pipeline_contract_preserves_masked_copies(device, contract, pipeline, trips):
    if not is_cuda():
        pytest.skip("NVIDIA contract-licensed loop pipelining")
    check_capabilities()
    block, width, guard = 128, 93, 128
    input = torch.arange(trips * block, dtype=torch.float32, device=device)
    storage = torch.full((max(trips, 1) * block + 2 * guard, ), -1000., dtype=torch.float32, device=device)
    output = storage[guard:-guard]
    expected = storage.clone()
    if trips:
        expected[guard:-guard].view(trips, block)[:, :width] = input.view(trips, block)[:, :width] + 1
    attributes = {}
    if contract in ("same_group", "distinct"):
        attributes = {
            (i, ): [("tt.experimental_alias_group", i if contract == "distinct" else 0)] for i in range(2)
        }
    elif contract == "immutable":
        attributes = {(0, ): [("tt.experimental_immutable", 1)]}
    options = dict(num_warps=4, num_stages=1, enable_contract_licm=False, enable_contract_load_reuse=False,
                   contract_pipeline_stages=0 if pipeline == "explicit3" else int(pipeline[-1]))
    function = _pipeline_contract_copy_explicit if pipeline == "explicit3" else _pipeline_contract_copy
    args = (input, output, trips, width, block)
    kernel = _compile_pipeline_contract(function, args, (1, ), attributes, **options)
    kernel[(1, 1, 1)](*args)
    assert torch.equal(storage, expected)
    assert torch.equal(input, torch.arange(trips * block, dtype=torch.float32, device=device))
    assert ("ttg.async_copy_global_to_local" in kernel.asm["ttgir"]) == (contract in ("distinct", "immutable"))


@pytest.mark.parametrize("contract", ["missing", "same_group"])
@pytest.mark.parametrize("trips", [2, 7])
def test_pipeline_overlapping_argument_views_preserve_recurrence(device, contract, trips):
    if not is_cuda():
        pytest.skip("NVIDIA global-memory pipeline dependence guard")
    check_capabilities()
    block, width = 128, 93
    storage = torch.full((trips + 3, block), -1000., dtype=torch.float32, device=device)
    storage[1].copy_(torch.arange(block, dtype=torch.float32, device=device))
    expected = storage.clone()
    for row in range(1, trips + 1):
        expected[row + 1, :width] = expected[row, :width] + 1
    # Distinct pointer values are views of the same allocation. The later
    # input row is exactly the preceding iteration's output row.
    input, output = storage[1:-2], storage[2:-1]
    attributes = {}
    if contract == "same_group":
        attributes = {(i, ): [("tt.experimental_alias_group", 0)] for i in range(2)}
    args = (input, output, trips, width, block)
    kernel = _compile_pipeline_contract(_pipeline_contract_copy_explicit, args, (1, ), attributes,
                                        num_warps=4, num_stages=1)
    kernel[(1, 1, 1)](*args)
    assert torch.equal(storage, expected)
    assert "ttg.async_copy_global_to_local" not in kernel.asm["ttgir"]


@triton.jit
def _dense_pipeline_rows(X, Y, x_row_stride, y_row_stride, x_head_stride, y_head_stride, HEADS: tl.constexpr,
                         WIDTH: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    X += pid * x_row_stride
    Y += pid * y_row_stride
    cols = tl.arange(0, WIDTH)
    for h in range(HEADS):
        mask = cols < WIDTH
        if MODE == "hole":
            mask = mask & (h < HEADS - 1)
        elif MODE == "pid":
            mask = mask & (pid == 0)
        src = h * x_head_stride + cols
        if MODE == "shift":
            dst = (h + 1) * y_head_stride + cols
        else:
            dst = h * y_head_stride + cols
        value = tl.load(X + src, mask, other=0., volatile=MODE == "volatile")
        if MODE == "rotate" or MODE == "escape":
            shift: tl.constexpr = WIDTH // 4 if MODE == "rotate" else -1
            offsets = h * x_head_stride + (cols + shift) % WIDTH
            value += tl.load(X + offsets, mask, other=0.)
        tl.store(Y + dst, value + 1., mask)


def test_dense_pipeline_rejects_invalid_options():
    if not is_cuda():
        pytest.skip("NVIDIA dense pipeline inference")
    from triton.backends.nvidia.compiler import CUDAOptions

    for depth in (True, 1, 5):
        with pytest.raises(ValueError, match="dense_pipeline_stages"):
            CUDAOptions(dense_pipeline_stages=depth)
    with pytest.raises(ValueError, match="dense_pipeline_guard"):
        CUDAOptions(dense_pipeline_guard="unknown")
    with pytest.raises(ValueError, match="one pipeline inference policy"):
        CUDAOptions(dense_pipeline_stages=4, contract_pipeline_stages=2)


@pytest.mark.parametrize("guard", ["drf", "interval"])
def test_dense_pipeline_preserves_overlapping_views(device, guard):
    if not is_cuda():
        pytest.skip("NVIDIA dense pipeline inference")
    check_capabilities()
    heads, width = 8, 128
    stride = heads * width
    x = torch.arange(3 * stride, device=device, dtype=torch.float32)
    y = torch.empty_like(x)
    args = (x, y, stride, stride, width, width, heads, width, "dense")
    options = dict(num_warps=2, num_stages=1)
    baseline = _dense_pipeline_rows.warmup(*args, grid=(3, ), **options)
    assert baseline.metadata.dense_pipeline_guard == "interval"
    kernel = _dense_pipeline_rows[(3, )](*args, dense_pipeline_stages=4, dense_pipeline_guard=guard, **options)
    assert baseline.metadata.dense_pipeline_stages == 0 and kernel.metadata.dense_pipeline_stages == 4
    assert torch.equal(y, x + 1.)
    assert kernel.metadata.dense_pipeline_guard == guard
    assert "ttg.async_copy_global_to_local" not in baseline.asm["ttgir"]
    assert "tt.experimental_alias_group" not in kernel.asm["ttir"]
    assert ("tt.get_num_programs" in kernel.asm["ttgir"]) == (guard == "drf")
    assert ("arith.cmpi uge" in kernel.asm["ttgir"]) == (guard == "interval")
    fast, fallback = kernel.asm["ttgir"].split("} else {", 1)
    assert "scf.if" in fast and "ttg.async_copy_global_to_local" in fast
    assert "tt.load" in fallback and "ttg.async_copy_global_to_local" not in fallback

    # Reuse the *same binary* with identical pointers, then with shifted views.
    # For one program there is no witness. For multiple programs a padding
    # head keeps adjacent rows disjoint. Both allow a genuine recurrence.
    kernel[(3, 1, 1)](x, x, *args[2:])
    assert torch.equal(x, y)
    for grid, row_stride in ((1, stride), (3, stride + width)):
        storage = torch.full((grid, heads + 1, width), -1000., device=device)
        storage[:, 0] = torch.arange(grid * width, device=device).view(grid, width)
        expected = storage[:, :1] + torch.arange(heads + 1, device=device)[None, :, None]
        kernel[(grid, 1, 1)](storage, storage[:, 1:], row_stride, row_stride, *args[4:])
        assert torch.equal(storage, expected)

    # A zero input head stride rereads head 1, including after it was updated.
    # The two row strides alone cannot rule out this loop-carried dependence.
    storage = torch.arange(3 * stride, device=device, dtype=torch.float32).view(3, heads, width)
    expected = (storage[:, 1:2] + 1.).expand_as(storage).clone()
    expected[:, 2:] += 1.
    kernel[(3, 1, 1)](storage[:, 1:], storage, stride, stride, 0, width, *args[6:])
    assert torch.equal(storage, expected)


@pytest.mark.parametrize("mode", ["rotate", "escape"])
def test_dense_pipeline_checks_additional_reads(device, mode):
    if not is_cuda():
        pytest.skip("NVIDIA dense pipeline inference")
    check_capabilities()
    heads, width = 8, 128
    stride = heads * width
    # Signed remainder can put the first column of a second read before
    # the start of the row. Keep a prefix to make that access valid.
    storage = torch.arange(2 * stride + width, device=device, dtype=torch.float32)
    x = storage[width:].view(2, heads, width)
    y = torch.empty_like(x)
    kernel = _dense_pipeline_rows[(2, )](x, y, stride, stride, width, width, heads, width, mode, num_stages=1,
                                         num_warps=2, dense_pipeline_stages=4, dense_pipeline_guard="drf")
    other = x.roll(-width // 4, dims=-1) if mode == "rotate" else storage[width - 1:-1].view_as(x)
    assert torch.equal(y, x + other + 1.)
    assert ("ttg.async_copy_global_to_local" in kernel.asm["ttgir"]) == (mode == "rotate")


@pytest.mark.parametrize("mode", ["hole", "pid", "shift", "volatile"])
def test_dense_pipeline_rejects_unsupported_accesses(device, mode):
    if not is_cuda():
        pytest.skip("NVIDIA dense pipeline inference")
    check_capabilities()
    grid, heads, width = 3, 8, 128
    stride = heads * width
    # Skipping the last head or all but program zero removes the cross-program
    # conflict for an output shifted by one head, even with dense row strides.
    storage = torch.arange((grid * heads + 1) * width, device=device, dtype=torch.float32).view(-1, width)
    output = torch.full_like(storage, -1000.) if mode in ("shift", "volatile") else storage[1:]
    expected = output.clone()
    if mode == "shift":
        expected[1:] = storage[:-1] + 1.
    elif mode == "volatile":
        expected[:-1] = storage[:-1] + 1.
    else:
        for pid in range(1 if mode == "pid" else grid):
            start = pid * heads
            count = heads if mode == "pid" else heads - 1
            expected[start:start + count] = storage[start] + torch.arange(1, count + 1, device=device)[:, None]
    kernel = _dense_pipeline_rows[(grid, )](storage, output, stride, stride, width, width, heads, width, mode,
                                            dense_pipeline_stages=4, dense_pipeline_guard="drf", num_stages=1,
                                            num_warps=2)
    assert torch.equal(output, expected)
    assert "ttg.async_copy_global_to_local" not in kernel.asm["ttgir"]


@pytest.mark.parametrize("ROW_COUNT", [0, 1, 2, 3])
@pytest.mark.parametrize("NUM_STAGES", [1, 2, 3, 4, 5])
def test_pipeline_epilogue(ROW_COUNT, NUM_STAGES, device):

    @triton.jit
    def kernel_up(output_ptr, input_ptr, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                  NUM_STAGES: tl.constexpr):
        row_step = tl.num_programs(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        for row_idx in tl.range(0, n_rows, row_step, num_stages=NUM_STAGES):
            row_start_ptr = input_ptr + row_idx * input_row_stride
            input_ptrs = row_start_ptr + col_offsets
            val = tl.load(input_ptrs, mask=mask, other=-float('inf'))
            val += 1.0
            output_row_start_ptr = output_ptr + row_idx * output_row_stride
            output_ptrs = output_row_start_ptr + col_offsets
            tl.store(output_ptrs, val, mask=mask)

    width = ROW_COUNT
    depth = 78
    x = torch.zeros(width, depth, device=device)
    y0 = torch.rand_like(x)
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    kernel_up[(1, )](y0, x, x.stride(0), y0.stride(0), n_rows, n_cols, BLOCK_SIZE, NUM_STAGES)
    assert (y0 == torch.ones_like(x)).all()


def random_bfloat16(shape, device):
    """
    Creates a random bfloat16 tensor where every element is a multiple of 1/8.
    This should avoid floating-point errors in downstream calculations, allowing
    for exact comparisons.
    """

    X = torch.randn(shape, device=device, dtype=torch.bfloat16)
    X *= 8.0
    X = torch.round(X)
    X *= 0.125
    return X


@triton.jit
def indirect_matmul_kernel(
    Out,
    stride_out1,
    A,
    stride_a1,
    B,
    stride_b1,
    Indices,
    K,

    # output tile size:
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    index_ptrs = Indices + tl.arange(0, BLOCK_K)

    m_offs = tl.arange(0, BLOCK_M)
    n_offs = tl.arange(0, BLOCK_N)[None, :]

    A_ptrs = A + n_offs
    B_ptrs = B + m_offs

    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k in range(0, K, BLOCK_K):
        idx = tl.load(index_ptrs)

        a = tl.load(A_ptrs + idx[:, None] * stride_a1)
        b = tl.load(B_ptrs + idx[:, None] * stride_b1)

        acc = tl.dot(b.T, a, acc=acc)
        index_ptrs += BLOCK_K

    # now write out the accumulator:
    Out_ptrs = Out + m_offs[:, None] + n_offs * stride_out1
    tl.store(Out_ptrs, acc)


@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [(128, 128, 128), (128, 128, 64), (128, 64, 128)])
@pytest.mark.parametrize("num_stages", [1, 3, 5])
def test_indirect_matmul(BLOCK_M, BLOCK_N, BLOCK_K, num_stages, device):
    if (num_stages > 3 or (num_stages >= 3 and (BLOCK_M, BLOCK_N, BLOCK_K) == (128, 128, 128))) and is_hip():
        pytest.skip("Not enough shared memory on HIP.")
    M = BLOCK_M
    N = BLOCK_N

    K = BLOCK_K * 2
    A = random_bfloat16((K, N), device=device)
    B = random_bfloat16((K, M), device=device)

    # Use arange for indices so it's numerically just a matmul
    Indices = torch.arange(K, device=device)
    Out = torch.empty((N, M), device=device, dtype=torch.float32)

    expect = torch.matmul(A.mT.to(torch.float32), B.to(torch.float32))

    indirect_matmul_kernel[(1, )](
        Out,
        Out.stride(0),
        A,
        A.stride(0),
        B,
        B.stride(0),
        Indices,
        K,
        BLOCK_M,
        BLOCK_K,
        BLOCK_N,
        num_warps=4,
        num_stages=num_stages,
    )
    torch.testing.assert_close(expect, Out)


@triton.jit
def matmul_kernel_persistent_scatter(a_ptr, b_ptr, c_ptr,  #
                                     M, N, K,  #
                                     BLOCK_SIZE_M: tl.constexpr,  #
                                     BLOCK_SIZE_N: tl.constexpr,  #
                                     BLOCK_SIZE_K: tl.constexpr,  #
                                     GROUP_SIZE_M: tl.constexpr,  #
                                     NUM_SMS: tl.constexpr):  #
    # Matmul using TMA and device-side descriptor creation
    dtype = c_ptr.dtype.element_ty
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    a_desc = tl.make_tensor_descriptor(
        a_ptr,
        shape=[M, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr,
        shape=[N, K],
        strides=[K, 1],
        block_shape=[BLOCK_SIZE_N, BLOCK_SIZE_K],
    )
    c_desc = tl.make_tensor_descriptor(
        c_ptr,
        shape=[M, N],
        strides=[N, 1],
        block_shape=[1, BLOCK_SIZE_N],
    )

    for tile_id in range(start_pid, num_tiles, NUM_SMS):
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (tile_id % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        offs_am = pid_m * BLOCK_SIZE_M
        offs_bn = pid_n * BLOCK_SIZE_N

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_SIZE_K

            a = a_desc.load([offs_am, offs_k])
            b = b_desc.load([offs_bn, offs_k])
            accumulator = tl.dot(a, b.T, accumulator)

        c = accumulator.to(dtype)
        c_desc.scatter(c, offs_am + tl.arange(0, BLOCK_SIZE_M), offs_bn)


def _supports_descriptor_scatter():
    if is_cuda():
        return torch.cuda.get_device_capability()[0] == 10
    return is_hip_cdna5()


@pytest.mark.skipif(not _supports_descriptor_scatter(),
                    reason="TMA/TDM Scatter only works on cloud Blackwell Chips or AMD CDNA5")
def test_scatter_pipeline(device):

    def alloc_fn(size, alignment, stream):
        return torch.empty(size, device=device, dtype=torch.int8)

    triton.set_allocator(alloc_fn)

    M, N, K, = 1024, 1024, 1024
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
    GROUP_SIZE_M = 4

    NUM_SMS = torch.cuda.get_device_properties(device).multi_processor_count
    grid_x = min(NUM_SMS, triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N))

    a = torch.randn(M, K, device=device, dtype=torch.float16)
    b = torch.randn(N, K, device=device, dtype=torch.float16)
    c = torch.empty((M, N), device=device, dtype=torch.float16)

    kernel = matmul_kernel_persistent_scatter[(grid_x, )](a, b, c, M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, GROUP_SIZE_M,
                                                          NUM_SMS)

    ref = torch.matmul(a, b.T)
    torch.testing.assert_close(c, ref)

    if is_cuda():
        # The inner K-loop still pipelines its descriptor reads. The outer
        # loop has no descriptor alias contract, so its store completion must
        # precede the next iteration's potentially overlapping global reads.
        ttgir = kernel.asm["ttgir"]
        assert "ttng.async_tma_copy_global_to_local" in ttgir
        assert ttgir.count("ttng.async_tma_scatter") == 1
        assert ttgir.count("tma_store_wait") == 1
        after_scatter = ttgir.split("ttng.async_tma_scatter", 1)[1].splitlines()[1]
        assert "ttng.async_tma_store_wait {pendings = 0 : i32}" in after_scatter
    else:
        # AMD: 5 async_tdm_wait ops total:
        #   2 from load pipeline (1 inside inner K-loop + 1 in epilogue)
        #   3 from store pipeline (1 seed before loop + 1 inside outer
        #     loop consuming previous iteration's token + 1 drain after loop)
        assert kernel.asm["ttgir"].count("async_tdm_wait") == 5, "expected pipelined TDM scatter"


@pytest.mark.parametrize("num_stages", [1, 2, 3])
def test_conditional_store_pipeline(num_stages, device):
    """
    Test for the conditional store pipelining bugfix.
    This reproduces the race condition where conditional code gets moved to epilogue cluster,
    causing users of loads to be scheduled in later clusters than the loads themselves.
    """
    check_capabilities()

    @triton.jit
    def conditional_store_kernel(
        arange_ptr,
        output_ptr,
        loop_stages: tl.constexpr,
        N: tl.constexpr,
        always_true_but_not_constexpr,
    ):
        for i in tl.range(0, N, num_stages=loop_stages):
            out_idx = tl.load(arange_ptr + i + tl.arange(0, 1))
            if always_true_but_not_constexpr:
                tl.store(output_ptr + out_idx, i + 1)

    N = 17
    arange = torch.arange(N, dtype=torch.int32, device=device)
    output = torch.zeros((N, ), dtype=torch.int32, device=device)

    conditional_store_kernel[(1, )](arange, output, num_stages, N, True)

    # Expected output: [1, 2, 3, 4, ..., N]
    expected = torch.arange(1, N + 1, dtype=torch.int32, device=device)
    assert torch.equal(output, expected)
