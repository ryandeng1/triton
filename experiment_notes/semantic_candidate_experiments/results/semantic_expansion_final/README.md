# Replicated reads in multi-loop kernels and recurrences

The opt-in prefetch pass can now move independent reads in loops that carry
state, follow fixed-stride pointer updates, and handle a reduction followed by
an output loop. The [existing selection policy](../corpus_final/protocol.json)
and the upstream JIT bodies are unchanged. No source annotations were added.

**Keep this opt-in.** Two B200 runs found repeatable gains on RMSNorm backward
and Hadamard–RoPE. The static selector averaged **0.973×** in both runs.
The broader sample of 214 specializations had three new proofs but no
launch with useful lookahead.

## What makes a read safe to move

The [analysis](../../../../lib/Analysis/GlobalMemoryEffects.cpp) assumes a
data-race-free invocation with ordinary memory and one CTA per program.
When two unordered programs execute the same masked read of the same bytes,
even a write by one of the readers would conflict with the other reader.
Only the active bytes of that read get this guarantee.

* Flat sibling loops may compute and consume state. Their results never prove
  equal addresses between programs. The whole function still undergoes
  effect checks. A pure elementwise external call between loops may stay in
  place, with no assumption about equality of its result.
* The induction variable agrees at corresponding iterations. A carried
  pointer also agrees if its initial value agrees and the backedge adds
  a loop-invariant, equal offset to **that same pointer**. This argument
  works for both scalar and tensor pointers. Other carries and loaded data
  cannot establish an address or mask. Signed integer min and max preserve
  equality of their inputs in the common analysis used by prefetch, DRF
  loop-invariant code motion and private-state promotion.
* The [rewrite](../../../../lib/Dialect/Triton/Transforms/PrefetchReplicated.cpp)
  keeps the original state first, appends prefetched values, and reuses the
  exact pointer increment for lookahead and the backedge. Both the two-loop
  and single-loop layouts preserve the original results and the order of
  dependent memory effects. Neither speculates past the final iteration.
  A singleton grid on the chosen axis or fewer than two trips takes the
  original load path. Several loops can transform independently, but the
  selector receives participation metadata only for one unambiguous
  transformed loop.

## Coverage

The [operator](operators.json.gz) and [test](tests.json.gz) comparisons
verified the original TTIR hashes, specialization keys and incoming loop
structure. They ran the current CUDA pipeline to the pass, then checked the
IR change and participation metadata. This comparison measures compiler
coverage without replaying captured user launches.

| Archived sample | Before | After | Actual launches with lookahead |
|---|---:|---:|---:|
| TritonBench | 0/60 | 3/60 | 0 |
| triton_kernels | 0/154 | 0/154 | 0 |

All three new cases were LayerNorm implementations. The four associated
launch records used 1,024 columns with a step of 1,024. They ran one trip.
There were no additional IR changes lacking participation metadata.

The separate [targeted suite](fixtures.json.gz) deliberately exercises the
new proofs. Six upstream bodies yielded 29 distinct baseline specializations.
Ten had sibling loops and 19 had a single loop with carried values. The
previous pass rejected all of those structures. Each now rewrites one loop
and produces both prefetch variants. Of 40 launch configurations, five
LayerNorm shapes ran one trip, three Hadamard shapes had one head and one
Mamba shape used one tile on the selected axis. The remaining **31** had a
peer and a next iteration. These counts say nothing about the frequency of
these patterns in production.

## Measurements

Speeds are relative to the same kernel and launch with DRF prefetch disabled.
The static column uses the unchanged analytic selector. The screen times its
shortlist on separate replay-safe inputs before scoring on three fresh seeds.
The last two rows use a geometric mean within each family and then equal
family weights. The repeat used a fresh process with the same binaries and
seeds and a warm disk cache.

| Family | Configurations | With lookahead | Static | Static repeat | Screen | Screen repeat |
|---|---:|---:|---:|---:|---:|---:|
| [TritonBench LayerNorm](../../corpus_layernorm.py) | 15 | 10 | 0.956× | 0.957× | 1.000× | 1.000× |
| [FlagGems RMSNorm input gradient](../../corpus_rms_backward.py) | 6 | 6 | 0.966× | 0.962× | 1.020× | 1.020× |
| [TorchAO Hadamard–RoPE](../../corpus_recurrence.py) | 12 | 9 | 0.989× | 0.988× | 1.007× | 1.007× |
| [SGLang Mamba state passing](../../corpus_mamba.py) | 7 | 6 | 0.980× | 0.985× | 1.000× | 1.000× |
| All configurations | 40 | 31 | **0.973×** | **0.973×** | **1.007×** | **1.007×** |
| Only launches with lookahead | 31 | 31 | 0.966× | 0.966× | 1.007× | 1.007× |

* RMSNorm can prefetch the weights in its second loop. For 128 rows of
  4,608 FP32 elements, the shared loop achieved **1.127× and 1.125×**.
  The static selector chose the duplicated version at 0.987× and 0.965×.
  At 2,048 rows the shared loop still reached 1.034× and 1.028× despite
  increasing the estimated wave count from one to two.
* Hadamard–RoPE keeps a running maximum, scratch exchanges and CTA barriers
  while prefetching two rotation inputs. The four-warp, eight-head case
  with 512 tokens reached **1.049× and 1.050×** with duplicated loops.
  A larger apparent 1.326× gain on a single-head control ran only the
  fallback. It supplies no evidence for a benefit from earlier reads.
* Mamba advances a decay pointer and optionally reads a sequence index
  clamped to the final token. The no-index configuration still selected
  the pointer load. Unused tensor arguments replace optional null pointers
  because the selector requires concrete bindings. Those branches are
  disabled. No Mamba or LayerNorm variant beat baseline by more than 2%.

The static selector chose prefetch in 28 configurations. One gained over 2%
in each run and 18 then 19 fell below 0.98×. The timing screen selected four
variants in each run with three gains above 2% and no losses below 0.98×.
These are isolated stages on one B200. Provider autotuning, other stages and
compilation costs can change the result for a complete workload.

The [cold run](upstream/summary.json) built 29 baselines in 7.70 s of compiler
time and 58 alternatives in 18.83 s. Building all plans took 27.07 s of wall
time and 0.32 s in the [repeat](repeat/summary.json). The estimated pilot GPU
cost was 1.41 s per run. Neither cost is included in the speedups.
Each run passed 1,280 reference checks across the candidates, dispatches
and CUDA graph replays.

## Next semantic question

Among the 211 unchanged specializations, 51 have a loop with two or more
ordinary loads and no ordinary store inside that loop. Many are matmuls or
attention kernels. First check which reads already pipeline. For remaining
misses, investigate which values can be reused across adjacent loops under a
proof that no intervening write can change the active bytes. Absence of an
ordinary store alone gives no permission to cross a synchronization point.

## Reproduction

Use the CUDA build and TritonBench revision in the
[collection guide](../corpus_final/REPRODUCE.md). Run from
`experiment_notes/semantic_candidate_experiments`. The [environment](upstream/environment.json)
records the parent Git revision, the locally built compiler hash, script
hashes and pinned source identities. The loader checks the upstream source
hashes before loading the selected functions.

```bash
python corpus_sources.py
python corpus_evaluate.py --extended --check-capture
work=$(mktemp -d)
export TRITON_CACHE_DIR="$work/cache"
python corpus_evaluate.py --extended --output "$work/upstream"
python corpus_evaluate.py --extended --output "$work/repeat"
python corpus_evaluate.py --rescore --output results/semantic_expansion_final/upstream
python corpus_evaluate.py --rescore --output results/semantic_expansion_final/repeat
```

For the broad replay, keep the original TTIR cache directories from the
earlier census. The comparison fails on a missing or different cached input.
Set `OPS_CACHE` and `TESTS_CACHE` to those paths.

```bash
python corpus_diagnose.py --cache "$OPS_CACHE" --output results/corpus_final/operators \
  --compare-output "$work/operators.json.gz"
python corpus_diagnose.py --cache "$TESTS_CACHE" --output results/corpus_final/tests \
  --compare-output "$work/tests.json.gz"
```

For the structural check on the new cases, run the same analysis on each
baseline specialization saved during the cold run.

```bash
python - "$work" <<'PY'
import gzip, json, sys
from pathlib import Path
from corpus_capture import digest, save
from corpus_diagnose import analyze
from triton.runtime.cache import _base32

root = Path(sys.argv[1])
records = {}
with gzip.open(root / 'upstream/decisions.json.gz') as f:
    rows = json.load(f)['rows']
for row in rows:
    base = row['binaries']['base']
    key = base['hash']
    if key not in records:
        path, = (root / 'cache' / _base32(key)).glob('*.ttir')
        meta = json.loads(path.with_suffix('.json').read_text())
        assert meta['hash'] == key
        result = analyze(path, row['options'], meta['target'], compare=True)
        assert result['category'] in ('multiple loops', 'loop-carried values')
        assert result['added_loops'] == 1
        records[key] = dict(result, name=base['name'], ttir=digest(path), cases=[])
    assert records[key]['facts'] == row['decision']['facts']
    records[key]['cases'].append(row['case'])
save(root / 'fixtures.json.gz', records)
PY
```
