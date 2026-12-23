# Reproducing the B200 scratch profiles

## Recheck the archived measurements

From `triton/experiment_notes/semantic_candidate_experiments`, run

```bash
python scratch_profile_report.py results/scratch_profile_final
```

This needs only Python 3.12 and the files in this checkout. It reads the
compressed Nsight Compute exports, checks the expected NVTX labels, kernel
names, grids, block sizes, register counts and dynamic shared bytes against
the archived timing cases, then recalculates [summary.json](summary.json).
It also verifies that the total number of instructions in the opcode pass
matches the median hardware instruction count in both counter groups.

## Collect new measurements

Use the [same build and adjacent TritonBench checkout](../scratch_rename_final/REPRODUCE.md)
as the timing run. The profiling driver requires identical cubin and TTIR
hashes. The archived captures used a single NVIDIA B200, Nsight Compute
2026.3.1, PyTorch 2.14.1+cu130 and Python 3.12. Put `ncu` and `nvdisasm`
on PATH. The process needs access to the GPU performance counters.

Run from `triton/experiment_notes/semantic_candidate_experiments` with the
same virtual environment active and the GPU idle.

```bash
export PYTHONPATH="$PWD/../../python/triton_kernels:$PWD" OMP_NUM_THREADS=1
work=$(mktemp -d)
for group in core opcode detail; do
  python -B scratch_profile.py --group "$group" --output "$work"
done
python scratch_profile_report.py "$work"
```

The [driver](../../scratch_profile.py) profiles the kernels in
[scratch_benchmark.py](../../scratch_benchmark.py) directly. Each measured
launch follows 15 warmups and a stream synchronization. Input initialization,
compilation, checks against reference values and other kernels are outside the
NVTX range. The bitmatrix kernel gets one fresh partial-sum array per launch.
The driver checks the compiled binary hashes on every application replay.
The paired order switches between off first and on first.

| Group | Pairs per case | Measurements | Raw export | NCU flags |
|---|---:|---|---|---|
| Core | 36 | CTA barrier wait, active warp-cycles, active and issuing scheduler cycles, instructions | [CSV](core.csv.gz) | [JSON](core.json) |
| Opcode | 1 | Executed warp instructions by opcode | [CSV](opcode.csv.gz) | [JSON](opcode.json) |
| Detail | 18 | Warp states, shared-memory wavefronts, bank conflicts, instruction-cache requests | [CSV](detail.csv.gz) | [JSON](detail.json) |

Each group starts a separate application. Core and detail use seeds 11, 22
and 33. Opcode uses seed 11. The opcode run instruments instructions and is
used only for execution counts. Application replay warms each kernel again
for every counter pass. We leave the GPU clocks and caches under normal
control. For timing, use the separate [CUDA graph measurements](../scratch_rename_final/README.md).
These small grids and brief kernels can show considerable variation under
instrumentation.

## Locate stalls within the output stage

Collect 36 additional pairs per kernel, with one application replay
pass. The initial 64-cycle trial dropped data for matmul. We discarded
that trial and sampled matmul every 512 cycles and LayerNorm every 64.
Neither final collection reported dropped bytes or buffer overflow.
The sampling interval parameter is the base-two exponent above 32 cycles.

```bash
metrics=smsp__pcsamp_sample_count
for kind in barrier short_scoreboard long_scoreboard wait dispatch_stall mio_throttle; do
  metrics="$metrics,smsp__pcsamp_warps_issue_stalled_$kind"
done
for name in matmul layer; do
  period=4
  if test "$name" = layer; then period=1; fi
  ncu --replay-mode application --nvtx --nvtx-include "regex:scratch_${name}_.*/" \
    --print-nvtx-rename kernel --clock-control none --cache-control none \
    --warp-sampling-interval "$period" --warp-sampling-max-passes 1 --metrics "$metrics" \
    -o "$work/$name" python -B scratch_profile.py --group core --launch
  ncu -i "$work/$name.ncu-repz" --page raw --csv --print-nvtx-rename kernel \
    --print-units base --log-file "$work/$name-raw.csv"
  ncu -i "$work/$name.ncu-repz" --page source --csv --print-source sass \
    --print-nvtx-rename kernel --log-file "$work/$name-sass.csv"
done
python scratch_profile_report.py "$work"
```

The [offline script](../../scratch_profile_report.py) checks each sampled
launch against the driver plan and verifies every per-instruction count
sums to the corresponding raw total. It uses offsets relative to the
first instruction. Matmul's region begins at the first changed instruction
at `0x45a0`. For LayerNorm it begins at the first block barrier at `0x7a0`.
The full [matmul instructions](matmul-sass.csv.gz) and [launch data](matmul-raw.csv.gz)
and the corresponding [LayerNorm instructions](layer-sass.csv.gz) and
[launch data](layer-raw.csv.gz) are archived. The derived
[site counts](samples.json) include only nonzero samples in each region.
