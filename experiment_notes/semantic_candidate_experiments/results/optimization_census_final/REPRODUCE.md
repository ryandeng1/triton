# Reproducing the compiler decision census

## Inspect the archived evidence

Run these commands from `triton/experiment_notes/semantic_candidate_experiments`.
Rescoring reconstructs every summary count from the compressed per-input
decisions with Python's standard library. It needs neither a GPU nor the
original compiler caches.

```bash
python optimization_census.py --output results/optimization_census_final --rescore
python - <<'PY'
from optimization_census import HERE, read
rows = read(HERE / "results/optimization_census_final/decisions.json.gz")
for row in rows:
    if row["suite"] == "language_tests":
        continue
    for event in row["events"]:
        if event[:2] == ["pipeline_memory", "rejected"]:
            print(row["key"][:12], row["site"], *event)
PY
```

## Trace an individual compiler run

Build this checkout with `make` from `triton/`. Set
`TRITON_OPTIMIZATION_DIAGNOSTICS=1` **before** the process starts. The native
switch is read once per process. It is cache neutral, so a cache hit produces
no new pass diagnostics. Use a fresh compiler cache for a JIT run or pass
an IR file to `triton-opt`. For example, from `triton/` using the Python 3.12
build directory used for the survey, run

```bash
TRITON_OPTIMIZATION_DIAGNOSTICS=1 \
  build/cmake.linux-x86_64-cpython-3.12/bin/triton-opt \
  test/TritonGPU/loop-pipeline.mlir --split-input-file \
  -tritongpu-assign-latencies -tritongpu-schedule-loops \
  -tritongpu-pipeline=num-stages=3 -o /dev/null 2> /tmp/triton-decisions.log
```

Each native stderr record begins with `TRITON_OPT`, followed by stage, outcome,
reason, operation and source location. The location is a basename, line and
column when available, otherwise `-`. The census captures stderr per worker
and module. It compresses identical records into arrays of those five fields
and a final multiplicity. It preserves no ordering between events.

## Collect new specializations

Use the CUDA build from this checkout with PyTorch and pytest installed. The
recorded target was an NVIDIA B200 (SM100). The CI warmup plugin uses fake
tensors to capture launch specializations, then compiles them without running
the kernels. The [sampler](../../optimization_sample.py) keeps up to 900 cases
per warmup-eligible operator test and 256 per language test, ordered by SHA-256
of the pytest node ID within each function. Some selected cases skip at runtime.
We excluded `test_topk.py` because this build lacks `triton.profiler`.

Run from `triton/` in the same shell through the end of the replay.

```bash
work=$(mktemp -d)
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/python/triton_kernels:$PWD/experiment_notes/semantic_candidate_experiments"
TRITON_CACHE_DIR="$work/warm-cache" TRITON_CI_COMPILE_TRACE_DIR="$work/trace" \
  python -m pytest -s --tb=short -p triton._compile_warmup -p optimization_sample \
  --warmup-only --warmup-workers 12 python/triton_kernels/tests python/test/unit/language \
  --ignore=python/triton_kernels/tests/test_topk.py
cd experiment_notes/semantic_candidate_experiments
python optimization_census.py --warm-cache "$work/warm-cache" --warm-trace "$work/trace" \
  --output "$work/warm-only" --workers 13 --verify
```

The original run selected 6,629 cases out of 34,717 collected. There were
4,999 completed warmup cases, 1,630 skips and 6,089 compilation records.
Multiple launches are possible in one test. These counts depend on the
target, checkout, installed libraries and test selection.

## Include the previously captured launches

The combined run also used the 60 TritonBench and 154 triton_kernels records
in [the previous study](../corpus_final/README.md). Its manifests are in the
repository. The original compiler caches are local artifacts. To collect
fresh manifests and caches, run just the upstream census section of the
[corpus guide](../corpus_final/REPRODUCE.md) in a separate shell. Set
`archive` below to that shell's work directory, containing `operators/`,
`tests/`, `ops-cache/` and `tests-cache/`. The archive collector launches real
kernels. No timing sweeps are needed.

```bash
python optimization_census.py --archive "$archive" \
  --operators "$archive/ops-cache" --tests "$archive/tests-cache" \
  --warm-cache "$work/warm-cache" --warm-trace "$work/trace" \
  --output "$work/combined" --workers 13 --verify
```

With the original local caches, omit `--archive` to use the checked-in
manifests. The reader checks the cache key, TTIR hash and kernel name for
each archived input. It also searches the default Triton cache for archived
entries. A fresh checkout, source path or compiler build can change cache keys
and location metadata. Use matching manifests and caches together.

## Understand the replay

[The replay driver](../../optimization_census.py) deduplicates by SHA-256 of
the exact TTIR bytes, CUDA target and CUDA option values, excluding external
library paths. It also restores `ALLOW_LHS_TMEM_LAYOUT_CONVERSION`, a
CUDA compiler setting captured outside the option structure, and includes
it in the identity when present. The measured passes precede bitcode linking.
Warmup records
use the original module's warps per CTA from TTGIR because final metadata
can include additional warp groups. Earlier archived inputs take precedence
over duplicate warmups. The site key uses the first Python file and line in
TTIR and the kernel name. This approximates a kernel definition and can merge
distinct generated functions or split one definition across source revisions.

The driver parses cached TTIR, runs the CUDA backend's normal TTGIR pipeline
and stops the next pass manager immediately after NVIDIA Membar. The
`--verify` control uses a fresh pool with diagnostics disabled and compares
serialized IR hashes at both checkpoints. A separate comparison reparses
each original cached TTGIR with the same printer. The paired comparison
tests whether tracing changed either IR. The cache comparison measures how
closely the replay reproduces the original lowering. Neither checks runtime
correctness or performance. Build and script fingerprints are recorded in
[environment.json](environment.json). The checkout hash is the base revision
before the local instrumentation changes.

The first run omitted the environment override used by 32 test
specializations. Comparing the original caches revealed a different
allocation for the left matrix operand in 15 of them. Restoring the
setting also split one merged pair. We reused the 5,728 verified records
with identical keys, input hashes, targets and options and reran the other
33 language-test cases with both diagnostic settings. The final driver
handles the override directly on a fresh replay. All operator and benchmark
group totals were unchanged.

`summary.json` counts event multiplicities, distinct affected inputs and
distinct affected sites separately. `mean_site_fraction` first divides the
number of affected variants by the total variants at each site, then takes
the unweighted mean across all sites in that group, including zeroes.
A stage can have several outcomes in one input. Summing across reasons or
passes double counts kernels.

## Check cached TTGIR and machine code

Run the [audit](../../optimization_audit.py) with `nvdisasm` on PATH after
creating a fresh combined census.

```bash
python optimization_audit.py --census "$work/combined" \
  --cache "$work/warm-cache" "$archive/ops-cache" "$archive/tests-cache" "$HOME/.triton/cache"
```

The audit reruns each replay that differed from the original cached TTGIR
and verifies that the new replay still matches the first with debug information
enabled. It then compares both modules using `str_nodebug()`, which omits
source locations and location-derived SSA name prefixes. It retains both
sets of hashes in [audit.json](audit.json). The original diagnostic-on versus
diagnostic-off comparison always includes debug information.

For every benchmark or operator input with a CTA write-after-read insertion
before `tt.reduce`, the audit also records the original cubin hash, shared
bytes, static `BAR.SYNC` instruction count, number of TTGIR reductions and the
largest count of reductions in a single IR region. A loop with a single
static reduction can have a conflict between iterations. Two reductions in
one region need not be adjacent. The static machine count includes internal
synchronization and other uses of barriers. Inspect the dataflow and shared
addresses before attributing any particular barrier to a temporary buffer.

For example, with the original TritonBench cache in `ops`, inspect the
archived LayerNorm kernel using

```bash
nvdisasm -g "$ops"/CNYGEWPNRH4HSDFMOHL2JEX54YCIWFVNAR5S5NIIK6WB5MX6EOJA/_layer_norm_fwd_row.cubin \
  | grep -E 'BAR[.]SYNC| LDS| STS'
```

## Look beyond the first reported effect

The [probe](../../optimization_probe.py) selects every record whose global
effect check stopped at `llvm.intr.assume`. It reruns the original pipeline
through the point immediately before latency assignment, after loop fusion.
It reparses the same IR twice and runs latency assignment alone. The control
keeps all operations. The second copy omits standalone assumption operations.
In each control the original rejection must recur. The check is deliberately
limited to observing the independence query. The copies never reach code
generation. This does not establish whether any assumption is safe to remove,
or whether the scheduler would generate a good pipeline.

```bash
python optimization_probe.py --census "$work/combined" \
  --cache "$work/warm-cache" "$archive/ops-cache" "$archive/tests-cache" "$HOME/.triton/cache"
```

The archived [probe results](probe.json.gz) are keyed by the same cache
hashes as the census. Each record retains counts of omitted operations and
the control and probe event lists. Unlike the census, each event has five
fields with no multiplicity because these are individual observations.

## Recreate the cross-pass counts

These queries only read the archived data. They show how a parameter sweep
can produce hundreds of hits at very few kernel definitions.

```bash
python - <<'PY'
from collections import Counter
from optimization_census import HERE, read
folder = HERE / "results/optimization_census_final"
rows = [r for r in read(folder / "decisions.json.gz") if r["suite"] != "language_tests"]
probes = read(folder / "probe.json.gz")

def count(label, hits):
    print(label, len(hits), "inputs", len({r["site"] for r in hits}), "sites")

def has(r, *prefix):
    return any(e[:len(prefix)] == list(prefix) for e in r["events"])

count("WAR before scratch users", [r for r in rows if any(
    has(r, "membar", "inserted", "cta_war", op)
    for op in ("tt.reduce", "tt.scan", "ttg.convert_layout"))])
count("Schedule cleared", [r for r in rows if has(r, "pipeline_memory", "rejected")
    or has(r, "partition_memory", "rejected", "schedule_cleared")])
count("Unscheduled read-only", [r for r in rows
    if has(r, "pipeline_load", "skipped", "no_dot_or_tmem_root")
    and has(r, "global_independence", "accepted", "no_stores")
    and not has(r, "global_independence", "rejected")
    and has(r, "pipeline_latency", "skipped", "no_inferred_latency")
    and has(r, "pipeline_memory", "skipped", "no_schedule")
    and all(sum(e[-1] for e in r["events"] if e[0] == stage) == 1
            for stage in ("pipeline_latency", "pipeline_memory"))])
print(Counter(tuple(e[2] for e in probes[r["key"]]["probe"]
                    if e[:2] == ["global_independence", "rejected"])
              for r in rows if r["key"] in probes
              and has(r, "partition_memory", "rejected", "schedule_cleared")))
PY
```
