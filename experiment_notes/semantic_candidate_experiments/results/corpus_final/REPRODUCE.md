# Reproducing the corpus study

Run from `triton/experiment_notes/semantic_candidate_experiments` with this
checkout's CUDA build installed. Use a quiet GPU for the two timing commands.
The [protocol](protocol.json) pins the original selector, residency helper
and analytic controls by content. The [original study](../participation_final/README.md)
is development data. None of its launches enter the new scores.

## Running the upstream census

The [collector](../../corpus_capture.py) observes resolved grids and arguments at
`CompiledKernel.launch_metadata` and captures compiler options before lowering.
It stores tensor metadata and scalar values. It does not retain tensor storage.
Each provider executes its own workload. Candidate probes compile the same
AST specialization without executing the alternatives. They reuse the selector's
trip-count and wave functions when the pass emits participation metadata.
This is a serial, process-local research tool. Run in a fresh interpreter so
preexisting JIT cache entries do not bypass option capture. The temporary hooks
are restored when a workload exits. A record counts a launch attempt, including
repeated dispatches, and does not measure production frequency.

The TritonBench checkout should be adjacent to Triton at revision
`1456ea53ae184e6d7fc6f1eeafbf8a9e43efead6`. The recorded environment used
Python 3.12, PyTorch 2.14.1+cu130, CUDA 13.0 and a B200. The following commands
create new output and cache directories. Do not reuse an old compiler cache
when measuring cold compilation.

```bash
work=$(mktemp -d)
python -m pip install --target "$work/deps" --no-deps \
  psutil==7.2.2 tabulate==0.10.0 tqdm==4.70.2 nvidia-ml-py==13.620.70 liger-kernel==0.8.7

PYTHONPATH="$work/deps:$PWD/../../../tritonbench" TRITON_CACHE_DIR="$work/ops-cache" \
  python corpus_capture.py operators --output "$work/operators"
PYTHONPATH="$PWD/../../python/triton_kernels" TRITON_CACHE_DIR="$work/tests-cache" \
  python corpus_capture.py tests --output "$work/tests"
python corpus_diagnose.py --cache "$work/ops-cache" --output "$work/operators"
python corpus_diagnose.py --cache "$work/tests-cache" --output "$work/tests"
```

The [TritonBench driver](../../corpus_operators.py) fixes the provider list,
uses input 0 and chooses the first remaining autotune configuration after
pruning. Flash attention backward uses causal inputs. This samples coverage,
without timing providers or claiming their autotuned best performance.
Failures remain in the workload manifest. Check the counts even on exit code
zero. The test driver takes the first, middle and last parameterization of
each test function, collapsing duplicate indices. Its sample includes CPU
and metadata tests, so test counts and observed GPU specializations differ.

[Structural diagnostics](../../corpus_diagnose.py) read the original cached
TTIR by binary hash, run the CUDA pass pipeline up to replicated prefetch,
and inspect MLIR operations. They rerun just that pass and verify the recorded
selected-load count. The first applicable structural exclusion wins. A loop
that passes these checks still needs the native legality proof. Re-run the
diagnostic before deleting the cache. The compressed capture and diagnostic
files contain per-specialization evidence keyed by the same hash.

## Measuring isolated kernels

The [source loader](../../corpus_sources.py) fetches pinned Python trees into
`SEMANTIC_SURVEY_CACHE` (default `/tmp/semantic-survey-cache`). Fixtures
verify the source file hash before loading only the named kernel definitions.
Provider registration is omitted and autotune configurations are bound
explicitly. The JIT bodies are unchanged. Fixture names, families, references
and launch settings belong to the benchmark harness. None enter the selector
as profitability features.

```bash
python corpus_sources.py
python corpus_evaluate.py --check-capture
python corpus_evaluate.py --stress --check-capture
TRITON_CACHE_DIR="$work/eval-cache" python corpus_evaluate.py --output "$work/upstream"
TRITON_CACHE_DIR="$work/stress-cache" python corpus_evaluate.py --stress --output "$work/stress"
python corpus_evaluate.py --rescore --output results/corpus_final/upstream
python corpus_evaluate.py --rescore --output results/corpus_final/stress
```

The collector check compares two real launches per fixture to the public
selector, including callable grids, cache hits and full resource reports.
Rescoring checks the pilot choices, seeds, round counts, variant coverage,
and regenerated summary without launching kernels or fetching sources.

The [evaluation driver](../../corpus_evaluate.py) writes all decisions and
compiler measurements before timing. It validates each available binary and
the public dispatch against a reference on four inputs. Three graph warmups
per binary precede each set of shuffled paired CUDA-event samples. LU needs a
fresh copy before every replay, outside the event interval. Its graphs contain
one launch. Overwrite-only graphs contain eight. Setup, copies, graph capture,
Python dispatch and validation are excluded from per-kernel speedups. GPU
clocks are unlocked. Short kernels can be sensitive to launch and timer costs.

Each pilot measures all variants once per round, so the full and pruned
timing screens share identical samples. The estimated screen device cost sums
the samples a given shortlist would need, skipping singleton lists. The
stored wall time covers the full sampling loop including resets. This is a
benchmark-only screen. Data-race freedom alone does not authorize replay of
arbitrary kernels.

The primary scores include every configuration with at least one distinct
loadable alternative, including static fallbacks. The known-opportunity
subset also requires positive lookahead. The fastest observed alternative
is determined from the same confirmation ratios used to score every policy,
including baseline. It is an optimistic reference. The random control
enumerates every baseline-preserving subset at the selector's shortlist size
for that configuration. Family-balanced speedup is the geometric mean of
the family geometric means. All speedups are ratios to prefetch disabled
on the same configuration. A 2% band is descriptive, not a significance test.

## Repeats and provenance

For the measurement-stability check, invoke the timing commands in fresh
processes using the same cache paths, with new output directories
`repeat_upstream` and `repeat_stress`. The same frozen matrices of inputs,
options, grids and seeds were used. Both repeats can also be checked with
`--rescore`. Run `python corpus_plot.py` with matplotlib installed to
regenerate the chart from the archived primary summaries.

The test census started before a change to how the operator driver records
provider errors. Its recorded collector hash therefore differs from the
operator census hash. Only the operator error handler changed, to preserve
parser exits and format the first 1,500 characters of failures. The capture
hooks, probes and pytest execution were identical. The mixed-FP8 test resets
the cache directory with the upstream `fresh_knobs` fixture. Diagnostics
also look in the default Triton cache by exact hash for those binaries.
The operator process printed a nanobind warning about cuBLASLt objects at
shutdown after the results were written. No timings used that process.
