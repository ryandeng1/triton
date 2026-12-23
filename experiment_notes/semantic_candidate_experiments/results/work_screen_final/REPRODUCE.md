# Reproducing the SM100 kernel survey

Run the commands from `triton/experiment_notes/semantic_candidate_experiments`.

## Recheck the archived results offline

```bash
python -B work_repeated.py
python -B work_report.py
```

The first command verifies the [repeated-load summary](../work_inductor_final/loads.md)
against the saved candidate records. The second rebuilds [sites.csv](sites.csv)
and [summary.json](summary.json) **in this directory**. Neither command needs
the GPU or the original compiler caches. They read the archived files even
if you have run the experiments below in a separate directory.

## Set up a fresh run

Use Bash in one shell with the local Triton CUDA build and its Python
environment active. The timing runs used Python 3.12, PyTorch 2.14.1+cu130,
an NVIDIA B200 and the [adjacent TritonBench checkout](../work_comparison_final/README.md#reproduction).
Put `nvdisasm` on PATH for disassembly and `ncu` for profiling.

```bash
work=$(mktemp -d /tmp/work-screen.XXXXXX)
export PYTHONPATH="$PWD/../../python/triton_kernels:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
original=(/tmp/tbcold1 /tmp/testscold2 /tmp/opt-diagnostic-warm "$HOME/.triton/cache")
```

The four original cache roots are local to the collection machine. The
[compiler census](../optimization_census_final/REPRODUCE.md#collect-new-specializations)
and [launch collection](../corpus_final/REPRODUCE.md) describe how to build
replacement caches. The scripts read `results/optimization_census_final/decisions.json.gz`
and the operator and test captures in `results/corpus_final` at fixed paths.
If cache keys or IR digests change, use the corresponding new manifests in
a separate copy of the experiment directory. A different checkout path can
change debug locations even with identical code.

## Rebuild the machine-code sample

First run the [external compilation instructions](../work_external_final/README.md#reproduction)
in this shell. They fetch the pinned sources and run `work_external.py` and
`work_alignment.py`, leaving both caches and indexes under `$study`.
Only the Inductor capture below runs GPU workloads. Its cache and output
directories must be new. The other commands use compilation or disassembly.

```bash
python -B work_screen.py --cache "${original[@]}" --output "$work/original.json.gz"
python -B work_specialize.py --cache "${original[@]}" --output "$work/scalars.json.gz"
python -B work_screen.py --cache "$study/base" --index "$study/index.json" \
  --output "$work/external.json.gz"
python -B work_screen.py --cache "$study/aligned" --index "$study/alignment.json" \
  --output "$work/aligned.json.gz"
python -B work_inductor.py --cache "$work/inductor-cache" --output "$work/inductor"
python -B work_screen.py --cache "$work/inductor-cache/triton" \
  --index "$work/inductor/index.json" --output "$work/inductor.json.gz"
python -B work_repeated.py --screen "$work" --output "$work/repeated.json" \
  --cache "${original[@]}" "$work/inductor-cache/triton" "$study/base"
python -B work_neighbors.py --screen "$work" --output "$work/neighbors.json.gz" \
  --cache "${original[@]}" "$work/inductor-cache/triton" "$study/base"
```

The original, external and Inductor files supply the three baseline groups.
The aligned and scalar-specialized variants are paired controls. Keep them
out of the baseline denominator. For the exact archived cache paths, see
the [load investigation](../work_inductor_final/loads.md#comparing-the-expanded-corpus).

## Repeat the GPU experiments

Run each command separately on an idle B200. The [paired comparison](../work_comparison_final/README.md)
explains the inputs, tuning and timing protocol. The checks and descriptor
experiments read the frozen winners from `results/work_comparison_final/bench-*.json`
and verify the baseline binaries. They do not automatically pick up new
tuning results in `$work/comparison`. Both disable PyTorch's reduced-precision
FP16 reductions. The initial comparison uses PyTorch's default.

```bash
python -B work_comparison.py --output "$work/comparison"
python -B work_checks.py --output "$work/live.json"
python -B work_gemm.py --output "$work/gemm.json"
python -B work_broadcast.py --cache /tmp/tbcold1 --inductor-cache /tmp/work-inductor-main/triton \
  --output "$work/broadcast.json"
python -B work_int4.py --cache /tmp/tbcold1 --output "$work/int4.json"
```

The last two commands require the original INT4 GEMM cache entry
`67a4ce7c5c`. The broadcast run also uses the two original Inductor GroupNorm
candidates `3bba5d8043` and `cb7ef6022c`. Match the archived keys, binaries,
PTX register names and instruction sequences when using substitute caches.
Each PTX experiment checks that reassembling the control reproduces the
archived instructions before comparing it with a local PTX edit.

## Collect the GEMM counters

Use Nsight Compute 2026.3.1 with access to hardware performance counters.
The `match` run uses the archived seed-11 winners for three paired launches
per size. The `controls` run profiles the baseline, specialized kernel,
native call and library implementation. Include every launch in an NVTX
range, including the library's separate reduction when present. Use the
CUDA graph runs above for latency.

```bash
for group in match controls; do
  if [[ $group == match ]]; then
    app=(work_comparison.py --pairs 3)
  else
    app=(work_checks.py)
  fi
  ncu --replay-mode kernel --nvtx --nvtx-include 'regex:work_.*/' \
    --clock-control none --cache-control none \
    --metrics smsp__inst_executed.sum,smsp__warps_launched.sum,sm__inst_executed_pipe_tensor_subpipe_hmma_op_hmma.sum,sm__inst_executed_pipe_tensor_subpipe_hmma_op_utchmma_utcqmma_utcomma_scope_1cta.sum,sm__inst_executed_pipe_tensor_subpipe_hmma_op_utchmma_utcqmma_utcomma_scope_2cta.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,launch__registers_per_thread \
    -o "$work/$group" python -B "${app[@]}" --profile --cases mm_512 mm_1024 mm_2048
  ncu -i "$work/$group.ncu-repz" --page raw --csv --print-nvtx-rename kernel \
    --print-units base --log-file "$work/$group.csv"
  gzip -c "$work/$group.csv" > "$work/$group.csv.gz"
done
```

These exports correspond to [match.csv.gz](match.csv.gz) and
[controls.csv.gz](controls.csv.gz). To summarize a new run, stage its
files under the matching `results/` subdirectories in a separate copy and
run `python -B work_report.py` there. Keep the new external and Inductor
indexes, comparison timings and screen files together with their own run.
