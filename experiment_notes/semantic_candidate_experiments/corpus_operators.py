"""Single-input TritonBench coverage driver, used in a serial census process.

Put the TritonBench checkout and its dependencies on PYTHONPATH. Cases are
explicit so a missing provider, unsupported platform or failed import remains
visible to the caller. Only the provider runs, without the suite's timing or
accuracy loops. Some backward providers also run forward to create the graph.
"""

from contextvars import copy_context
from functools import lru_cache
import importlib.metadata
from pathlib import Path
import random
import subprocess
from unittest.mock import patch

import numpy as np
import torch
from triton.runtime.autotuner import Autotuner


PIN = "1456ea53ae184e6d7fc6f1eeafbf8a9e43efead6"
PROVIDERS = {
    "vector_add": "triton_add",
    "vector_exp": "triton_exp",
    "low_mem_dropout": "triton_dropout seeded_dropout",
    "softmax": "triton_softmax",
    "sum": "triton_sum",
    "moe_fused_mul_sum": "triton",
    "layer_norm": "triton_layer_norm triton_fused_layer_norm",
    "rms_norm": "triton_fused_rmsnorm",
    "welford": "triton_welford test_no_welford",
    "gather_gemv": "triton_gather_gemv",
    "jagged_mean": "triton_jagged_mean_simple_fused triton_jagged_mean_variable_length_loop",
    "jagged_softmax": "triton_jagged_softmax_simple_fused triton_jagged_softmax_tile triton_jagged_softmax_variable_length_loop",
    "jagged_sum": "triton_jagged_sum_no_pad_simple_fused triton_jagged_sum_no_pad_variable_length_loop",
    "bf16xint16_gemm": "bf16xbf16 bf16xint16 bf16xint16_casted",
    "int4_gemm": "triton_int4_gemm preprocessed_triton_int4_gemm",
    "gemm": "triton_tutorial_matmul matmul_partition_k triton_persistent_matmul triton_ops_matmul streamk_matmul "
            "triton_tma_persistent_matmul triton_tma_matmul triton_descriptor_persistent_matmul "
            "triton_warpspec_descriptor_persistent_matmul triton_warpspec_tma_matmul "
            "triton_warpspec_tma_persistent_matmul triton_warpspec_tma_persistent_splitk_matmul",
    "grouped_gemm": "triton_grouped_gemm",
    "fp8_gemm": "triton_fp8_gemm triton_persistent_fp8_gemm",
    "template_attention": "test_no_exp2 test_with_exp2",
    "flash_attention": "triton_tutorial_flash_v2 triton_tutorial_flash_v2_tma",
    "fp8_attention": "triton_flash_v2 triton_flash_v2_tma",
    "gdpa": "gdpa gdpa_opt gdpa_opt_sorted triton_autows_gdpa",
    "cross_entropy": "liger_cross_entropy_loss",
    "embedding": "liger_embedding",
    "kl_div": "liger_kl_div",
    "jsd": "liger_jsd",
    "fused_linear_cross_entropy": "liger_lm_head_ce",
    "fused_linear_jsd": "liger_lm_head_jsd",
}
BACKWARD = {"layer_norm", "rms_norm", "flash_attention", "softmax", "cross_entropy", "embedding",
            "kl_div", "jsd", "fused_linear_cross_entropy", "fused_linear_jsd"}


def cases():
    for operator, providers in PROVIDERS.items():
        for provider in providers.split():
            yield f"{operator}/{provider}/fwd"
            if operator in BACKWARD:
                yield f"{operator}/{provider}/bwd"


@lru_cache(maxsize=1)
def environment():
    import tritonbench
    root = Path(tritonbench.__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise RuntimeError(f"Expected TritonBench {PIN}, found {revision}")
    deps = ("psutil", "tabulate", "tqdm", "nvidia-ml-py", "liger-kernel")
    versions = {}
    for name in deps:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(revision=revision, dependencies=versions)


def run(case):
    """Execute a named provider. Errors propagate to the census recorder."""
    # Some providers install a Triton allocator, scoped to a context variable.
    return copy_context().run(_run_provider, case)


def _run_provider(case):
    operator, provider, mode = case.split("/")
    env = environment()
    from tritonbench.operators import load_opbench_by_name
    from tritonbench.utils.env_utils import apply_precision
    from tritonbench.utils.input import input_cast
    from tritonbench.utils.parser import get_parser

    args = get_parser().parse_args(["--op", operator, "--only", provider, "--mode", mode, "--num-inputs", "1"])
    cls = load_opbench_by_name(operator)
    choices = []
    prune, invoke = Autotuner.prune_configs, Autotuner.run

    def first(tuner, kwargs):
        configs = prune(tuner, kwargs)
        if not configs:
            raise RuntimeError(f"No autotune configurations left for {tuner.base_fn.__name__}")
        choices.append(dict(kernel=tuner.base_fn.__name__, count=len(configs), config=str(configs[0])))
        return configs[:1]

    def isolated(tuner, *args, **kwargs):
        with patch.object(tuner, "cache", {}):
            return invoke(tuner, *args, **kwargs)

    # The suite normally enumerates (and allocates) every input on creation.
    # Restrict counting to our one requested input, keep the actual generator.
    # Its seed helper also replaces torch.manual_seed globally.
    old_py, old_np = random.getstate(), np.random.get_state()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        with (patch.object(cls, "get_available_num_inputs", lambda self: 1),
              patch.object(torch, "manual_seed", torch.manual_seed), torch.random.fork_rng(),
              patch.object(Autotuner, "prune_configs", first), patch.object(Autotuner, "run", isolated)):
            # The upstream Triton flash attention backward requires causal input.
            extra = ["--causal"] if operator == "flash_attention" and mode == "bwd" else []
            op = cls(args, extra)
            if not op.get_backend(provider).enabled:
                raise RuntimeError(f"Provider {provider} disabled by TritonBench")
            op._cur_input_id = 0
            inputs = op.get_example_inputs()
            if inputs is None:
                raise ValueError("No example input")
            op.example_inputs = input_cast(torch.is_tensor, lambda x: x.to(op.device), inputs)
            apply_precision(op, op.tb_args.precision)
            fn = op._get_bm_func(provider)
            fn()
            torch.cuda.synchronize()
            return dict(**env, operator=operator, provider=provider, mode=mode, input_id=0,
                        precision=op.tb_args.precision, extra=extra, autotune_first=choices)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        random.setstate(old_py)
        np.random.set_state(old_np)
