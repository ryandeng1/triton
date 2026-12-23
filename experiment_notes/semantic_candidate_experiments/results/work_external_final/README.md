# External CUDA compilation sample

The [baseline index](index.json) covers 58 upstream JIT definitions. There are
28 from FlagGems, 16 from AITER, 12 from Liger and two from Transformer Engine.
Each entry gives the upstream repository, revision, path, source digest, line,
typed arguments, compile-time constants and digests of the generated files.
The key is the compiler cache hash in the generated JSON metadata. The family
field uses the source filename stem. Similar operations can occur in several
files, and a single file can contain several operations.

The [driver](../../work_external.py) compiles the original Python function
bodies individually with the default CUDA SM100 options. We selected separate
operations for coverage, with one explicit specialization each. We omitted
provider registration, autotuning and naming decorators. The sample requires
standalone JIT definitions with resolvable dependencies. Two multi-block
softmax definitions in Liger used unsupported `tl.float32(...)` constructors,
so the sample uses its single-block forward and backward definitions.

The [alignment control](../../work_alignment.py) assumes all pointer arguments
have 16-byte aligned base addresses. Under that assumption only the entry
pointer attributes change. The control checks the pre-optimization IR text,
specializations, target and compiler options for every pair. The [control
index](alignment.json) is keyed by the aligned cache hash and includes
`original_key` linking back to the baseline. Alignment of the pointer alone
does not guarantee alignment of a row, strided access or sliced view. Neither
variant adds scalar divisibility or aliasing facts.

These are compile-only samples. We did not validate provider dispatch, concrete
input alignment, numerical results or runtime. Neither the selection nor the
number of generated instructions estimates production frequency.

## Reproduction

Use a built Triton checkout and CUDA toolchain. From
`experiment_notes/semantic_candidate_experiments`, run the following commands.
The first Python invocation fetches missing pinned upstream sources. Skip it
when the source trees are already available in `/tmp/semantic-survey-cache`.

```sh
python -B - <<'PY'
from pathlib import Path
from semantic_prevalence_survey import SPECS, fetch
for spec in SPECS:
    fetch(spec, Path('/tmp/semantic-survey-cache'))
PY
study=$(mktemp -d /tmp/work-external-rerun.XXXXXX)
python -B work_external.py --cache "$study/base" --output "$study"
python -B work_alignment.py --baseline "$study/base" --index "$study/index.json" \
  --cache "$study/aligned" --output "$study/alignment.json"
```

Cache keys and generated hashes can change with the compiler build, source
paths and toolchain. Keep the two compilations in the same environment.
