# Reproducing the shared-memory experiment

Use this checkout's native CUDA build, Python 3.12, PyTorch and the B200
environment described in the [earlier census](../optimization_census_final/REPRODUCE.md).
Put `nvdisasm` and `compute-sanitizer` on PATH. The benchmark also reads the
unmodified LayerNorm tutorial from an adjacent TritonBench checkout at
`1456ea53ae184e6d7fc6f1eeafbf8a9e43efead6`.

## Verify the archived results offline

From `triton/experiment_notes/semantic_candidate_experiments`, run

```bash
python scratch_census.py --rescore --output results/scratch_rename_final
python - <<'PY'
from collections import Counter
from statistics import median
from scratch_census import HERE, read
import json

folder = HERE / "results/scratch_rename_final"
rows = read(folder / "pairs.json.gz")
assert all(r["base"]["shared"] == r["renamed"]["shared"] for r in rows)
for r in rows:
    assert (r["base"]["ir"] != r["renamed"]["ir"]) == bool(r["moves"])
for group in (rows, [r for r in rows if r["suite"] != "language_tests"]):
    print("Affected variants by definition")
    print(Counter(r["site"] for r in group if r["moves"]))
    print("Moves by operation")
    print(Counter(e[3] for r in group for e in r["renamed"]["events"]
                  if e[1] == "accepted" for _ in range(e[-1])))
checked = {r["kernel"]: r["variants"] for r in json.loads((folder / "racecheck.json").read_text())["results"]}
for path in sorted(folder.glob("bench-*.json")):
    for row in json.loads(path.read_text())["results"]:
        a, b = (row["variants"][mode] for mode in ("off", "on"))
        assert row["exact_checks_passed"] and a["ttir"] == b["ttir"]
        assert a["shared_bytes"] == b["shared_bytes"]
        resources = checked[row["kernel"]]
        for mode in ("off", "on"):
            assert resources[mode]["cubin"] == row["variants"][mode]["cubin"]
        assert resources["off"]["blocks_per_sm"] == resources["on"]["blocks_per_sm"]
        ratios = [u / v for u, v in zip(row["samples_us"]["off"], row["samples_us"]["on"], strict=True)]
        assert median(ratios) == row["paired_off_over_on"]["median"]
        print(path.name, row["kernel"], a["bar_sync"], b["bar_sync"], round(median(ratios), 4))
PY
```

## Build and test

Run from `triton/` with the virtual environment activated. The optimizer
switch belongs to the compiler cache key. Start a fresh interpreter when
switching a JIT workload between modes. The benchmark handles this by clearing
the per-function JIT cache and compiling in separate cache directories.

```bash
make
build_dir=$(PYTHONPATH=./python python -c 'from build_helpers import get_cmake_dir; print(get_cmake_dir())')
(cd "$build_dir" && ninja triton-opt && lit -v -j 5 test)
export PYTHONPATH="$PWD/python/triton_kernels"
export OMP_NUM_THREADS=1
study=experiment_notes/semantic_candidate_experiments
work=$(mktemp -d)
TRITON_CACHE_DIR="$work/cache" TRITON_RENAME_SCRATCH=1 TRITON_OPTIMIZATION_DIAGNOSTICS=1 \
  python -m pytest -s --tb=short @"$study/results/scratch_rename_final/gpu_tests.txt"
```

The [GPU test list](gpu_tests.txt) includes affected matmul and reduction
tests identified from the compile traces, a bitmatrix metadata case and the
NVFP4 conversion parameter sweep. The compiler [IR tests](../../../../test/TritonNvidiaGPU/membar.mlir)
check a dead earlier allocation, a live allocation that must stay intact,
a tight peak and rerunning the barrier pass.

## Replay the census

The [paired driver](../../scratch_census.py) reads the same cached TTGIR twice
per specialization. It restores the original compiler options, compares IR
through NVIDIA Membar and checks the shared byte count against the original
cache. Every changed case is compiled through PTX and cubin in both modes.
The driver counts static `BAR.SYNC` instructions with `nvdisasm`. It records
the IR fingerprints, decisions, shared bytes and the hashes of the newly
generated cubins for changed kernels. Unchanged IR needs no disassembly.

For a fresh corpus, follow the [census instructions](../optimization_census_final/REPRODUCE.md)
to obtain matching compiler caches and `decisions.json.gz`. Set `warm`,
`ops`, `tests` and `census` below to the warmup cache, TritonBench cache,
operator test cache and directory with that census. The original caches
are local and are unnecessary for offline rescoring.

```bash
python "$study/scratch_census.py" --census "$census/decisions.json.gz" \
  --cache "$ops" "$tests" "$warm" "$HOME/.triton/cache" \
  --workers 14 --output "$work/paired"
```

## Check races and time the kernels

The [benchmark](../../scratch_benchmark.py) uses PyTorch reference values,
including exact integer-valued floating-point inputs for both matrix
multiplication and the LayerNorm gradient reduction. The bitmatrix kernel
updates partial counts in place. Its graph uses distinct copies per launch
and restores them before each timing interval. Use a quiet GPU for timing.

```bash
compute-sanitizer --target-processes application-only --tool racecheck --error-exitcode 42 \
  --kernel-name kns=_create_row_idxs --kernel-name kns=_bitmatrix_metadata_compute_stage1 \
  --kernel-name kns=_layer_norm_bwd_dwdb --kernel-name kns=_matmul_NNN \
  python "$study/scratch_benchmark.py" --check-only --output "$work/check.json"
for seed in 11 22 33; do
  python "$study/scratch_benchmark.py" --seed "$seed" --rounds 100 \
    --output "$work/bench-$seed.json"
done
```

The check-only run launches each compiled variant once outside graph timing.
The [archived check](racecheck.json) includes the CUDA driver's maximum
active blocks per SM for the same cubins as all three timed runs. The
driver query was added after timing, so a new timed run also records these
fields directly.
The matrix multiplication setup also uses the original library launcher to
bind the arguments. Each timed graph repeats an isolated kernel 16 or 64
times. The driver divides CUDA event time by this count and alternates which
mode runs first in each pair. It reports the median of paired baseline time
divided by renamed time, with the 10th and 90th percentiles. These are
sample percentiles. No tuning, kernel selection or timing of end-to-end
workloads is performed by the compiler.
