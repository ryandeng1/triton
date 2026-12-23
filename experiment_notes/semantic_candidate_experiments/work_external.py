"""Compile a selection of pinned upstream JIT definitions for CUDA SM100.

Run with the source trees from semantic_prevalence_survey.py. No host wrappers,
allocations, launches or contracts. The hand-selected specializations cover
different operations and are not a frequency sample of deployed workloads.
"""
import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path

from semantic_prevalence_survey import SPECS

HERE = Path(__file__).resolve().parent
ROOTS = {
    "FlagGems": "src/flag_gems/ops",
    "AITER": "aiter/ops/triton/_triton_kernels",
    "Liger": "src/liger_kernel/ops",
    "TransformerEngine": "transformer_engine/common/triton",
}

# File, entry point, runtime signature (in argument order), constexpr values
# (in declaration order). The manifest expands both lists into named arguments.
TYPES = dict(p="*fp32", h="*fp16", b="*bf16", j="*i32", l="*i64", a="*i8", t="*i1",
             i="i32", f="fp32", u="u64")
CASES = {
    "FlagGems": [
        ("affine_grid_generator_backward", "_affine_grid_generator_backward_2d_kernel", "ppiii", False, 128),
        ("argwhere", "argwhere_scan_kernel", "jjji", 1024),
        ("batch_norm_stats", "batch_norm_stats_kernel", "hppiiiiif", 16, 128),
        ("batch_norm_update_stats", "batch_norm_update_stats_kernel", "hppppiiif", True, 512),
        ("cdist", "_cdist_backward_kernel", "pppppiiiif", 16, 64),
        ("choose_qparams_optimized", "_minmax_kernel", "ppi", 1024),
        ("convert_indices_from_coo_to_csr", "_coo_to_csr_lower_bound_kernel", "jjiiii", 256),
        ("corrcoef", "_corrcoef_mean_kernel", "ppiiii", 256),
        ("corrcoef", "_corrcoef_cov_kernel", "pppiiiiii", 16, 64),
        ("cosine_embedding_loss", "_cosine_embedding_loss_final_reduce_kernel", "ppif", 512),
        ("cov", "_cov_mean_kernel", "pppiifii", True, 256),
        ("cummax", "cummaxmin_backward_kernel", "plpiii", 256),
        ("digamma_", "digamma_kernel", "ppi", 256),
        ("geqrf", "_geqrf_panel_factor_kernel", "ppiiiii", 128),
        ("mm", "mm_kernel_syrk", "hhiiiiii", 64, 32),
        ("multi_margin_loss", "_multi_margin_loss_kernel", "plppiif", 2, True, False, 128),
        ("nanmean", "nanmean_global_single_kernel", "ppi", 1024),
        ("norm_except_dim", "_acc_inner_kernel", "ppiiif", True, 512),
        ("one_hot", "one_hot_kernel", "ljii", 16, 128),
        ("scatter_add", "scatter_add_kernel_1", "iiplpi", 256, 4),
        ("std", "_std_fused_dim_kernel", "ppiiiif", 8, 128),
        ("svd", "_rank1_svd_kernel", "pppp", 256, 1, True, 128),
        ("trace", "trace_kernel", "ppiii", 256),
        ("tril", "_tril_rows_kernel", "ppi", 256, 256, 16, 64),
        ("triplet_margin_loss", "triplet_margin_loss_p2_kernel", "ppppiiff", True, 8, 128),
        ("vdot", "dot_kernel", "pppi", 1, 1, 512),
        ("_native_multi_head_attention", "_out_projection_kernel", "hhhhii", 64, 64, 32),
        ("_embedding_bag_per_sample_weights_backward", "_embedding_bag_per_sample_weights_backward_kernel",
         "hhllhiiii", 128, 128),
    ],
    "AITER": [
        ("attention/block_lut", "_block_attn_mask_to_lut_kernel", "ajjjiiiiiii", 256),
        ("attention/sparse_attention_dsv4", "_compute_topk_lens_kernel", "jjiit", 256),
        ("attention/sparse_attention_dsv4", "_compute_combined_lens_kernel", "jjj", 64, 4, 128),
        ("attention/sparse_mla_dsv4_train", "_bwd_dkv_gather_kernel", "pjjpiiiiii", 128, 16),
        ("conv/conv_3x3_winograd_f4x3", "_winograd_f4x3_batched_gemm_kernel", "hhp", 128, 128, 128, 64, 64, 32, 8),
        ("cross_entropy", "_ce_local_softmax_stats_kernel", "bilipiii", 1024),
        ("cross_entropy", "_ce_grad_scale_kernel", "bipii", 1024),
        ("moe/reduce", "_scatter_grouped", "buuibuijiiii", 256, False),
        ("moe/sonicmoe/token_gather", "token_gather_sum_kernel", "bpjjbi", 1024, 8, 1024, 1, 1024, 1, 128, 8, False, False),
        ("moe/sonicmoe/backward", "db1_kernel", "bpj", 512, 8, 64, 16, False),
        ("normalization/norm", "_layernorm_kernel", "bbbbppiiiif", 1024),
        ("normalization/norm", "_layernorm_bwd_dwdb_triton_v2", "bbppippii", 32, 32),
        ("normalization/rmsnorm", "_rms_norm_kernel", "bbbpiiiif", 1024, True),
        ("normalization/rmsnorm", "_rmsnorm_bwd_dg_reduce_triton", "ppiii", 32, 32),
        ("rope/fused_qk_norm_rope_cached", "_fused_qk_norm_rope_cached_kernel", "bbbbpiiiiiif", 8, 128),
        ("softmax", "_softmax_kernel_online", "bbiii", 1024),
    ],
    "Liger": [
        ("attn_res", "_attn_res_fwd_kernel", "bbbbppiii", 1e-5, 256, 4),
        ("attn_res", "_attn_res_bwd_kernel", "bbbbppbppiiif", 256, 4),
        ("fused_ce_tvd", "_fused_ce_tvd_forward_kernel", "bibilpppppi", -100, 1024),
        ("fused_ce_tvd", "_fused_ce_tvd_backward_kernel", "bibilpppppbii", -100, 1024),
        ("fused_linear_kl_div", "_kl_div_kernel", "bibipilifff", -100, 1024, True),
        ("grpo_loss", "_selective_log_softmax_kernel", "blppaiiii", 1.0, 128, 4096, 1024),
        ("llama4_rope", "_llama4_rope_kernel", "bbpiiiiiiif", 64, 16, 4, 64),
        ("poly_norm", "_poly_norm_backward_kernel", "bibibibpipibii", 4, 512),
        ("softmax", "_softmax_single_block_forward_kernel", "bibii", 1024),
        ("softmax", "_softmax_single_block_backward_kernel", "bibibii", 1024),
        ("vocab_parallel_cross_entropy", "liger_vocab_parallel_ce_forward_kernel", "bipiplppiii", 1024, False),
        ("vocab_parallel_cross_entropy", "liger_vocab_parallel_ce_backward_kernel", "piplpiiiff", False, 1024),
    ],
    "TransformerEngine": [
        ("cross_entropy", "cross_entropy_backward_kernel", "blpjpiiiii", True, 0.0, 1024),
        ("grouped_dbias_dscales", "_grouped_dbias_kernel", "bpjpbpi", True, 4, 16, 64),
    ],
}


def compile_case(spec, case, sources):
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    package, revision = spec["name"], spec["revision"]
    module, name, types, *constants = case
    rel = f"{ROOTS[package]}/{module}.py"
    path = sources / f"{package}-{revision}" / rel
    data = path.read_bytes()
    node, = [n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef) and n.name == name]
    # Drop provider registration, autotuning and naming hooks. Preserve the
    # original body and source locations. Only single-function entries qualify.
    if not any(ast.unparse(d).startswith("triton.jit") for d in node.decorator_list):
        raise ValueError(name)
    node.decorator_list = []
    namespace = dict(triton=triton, tl=tl, __name__=package + "." + module.replace("/", "."))
    exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
    fn = triton.jit(namespace[name])
    runtime = [p.name for p in fn.params if not p.is_constexpr]
    constexpr = [p.name for p in fn.params if p.is_constexpr]
    sig = dict(zip(runtime, (TYPES[t] for t in types), strict=True))
    const = dict(zip(constexpr, constants, strict=True))
    signature = {n: sig.get(n, "constexpr") for n in fn.arg_names}
    kernel = triton.compile(ASTSource(fn, signature, constexprs=const), target=GPUTarget("cuda", 100, 32))
    files = {Path(p).suffix: Path(p) for p in kernel.metadata_group.values()}
    hashes = {ext: sha256(files[ext].read_bytes()).hexdigest() for ext in (".ttir", ".ttgir", ".cubin", ".json")}
    key = json.loads(files[".json"].read_text())["hash"]
    if key != kernel.hash:
        raise ValueError("cache key mismatch")
    return key, dict(site=f"{path.name}:{node.lineno}/{name}", package=package, family=Path(module).name,
                     revision=revision, repository=spec["repository"], path=rel, function=name, line=node.lineno,
                     source_sha256=sha256(data).hexdigest(), signature=signature, constants=const, sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("/tmp/semantic-survey-cache"))
    parser.add_argument("--cache", type=Path, default=Path("/tmp/work-external-cache"))
    parser.add_argument("--output", type=Path, default=HERE / "results/work_external_final")
    args = parser.parse_args()
    os.environ["TRITON_CACHE_DIR"] = str(args.cache.resolve())
    index = {}
    for spec in SPECS:
        for case in CASES[spec["name"]]:
            key, record = compile_case(spec, case, args.sources.resolve())
            if key in index:
                raise ValueError(f"duplicate key {key}")
            index[key] = record
            print(len(index), record["site"], key[:10], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "index.json").open("x") as out:
        json.dump(index, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
