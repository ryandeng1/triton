# Inferring stable reads from race freedom

The opt-in CUDA option `enable_drf_licm=True` assumes a data-race-free
invocation. It does not check for races. The compiler infers a property of
individual reads from the program, without a kernel name, argument index,
alias group or immutable-input annotation.

## Why a second reader matters

The [pinned AITER forward kernel](../../vendor/aiter/rmsnorm_upstream.py#L149)
assigns each logical program a sequence of rows. Every participating program
loads the same masked weight vector. If any ordinary store wrote one of those
active bytes, a *different* program's ordinary read would conflict with the
store. Without ordering between those programs, that execution would violate
the race-freedom premise. Thus the weight load can move outside the row loop.

The proof concerns only the bytes actually read. The same argument can still
have a writable region. It provides no general independence between iterations
and the compiler adds no alias or immutable attributes.

[GlobalMemoryEffects](../../../../lib/Analysis/GlobalMemoryEffects.cpp)
recognizes an unconditional, signed `scf.for` from `program_id(0)` to a common
bound with step `num_programs(0)`. After ordinary LICM, it tracks equality of
logical tensor values across programs through a limited set of deterministic
pointer, integer and layout operations. The address and mask must both be
replicated. An explicit `other` must be loop invariant. A load before the
first store or nested region is eligible. The initial scope is a single
entry-block loop without carried values, one CTA per program, no CLC, no
opaque calls, synchronization, volatile or atomic memory. Pure reductions
used by RMSNorm are supported.

[LICM](../../../../lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp)
emits two versions of the loop. If both grid X and row count exceed one,
programs 0 and 1 execute the first iteration. The hoisted load still masks
out inactive programs (`pid < rows`) and retains its column mask. Otherwise
the original loop runs. For example, a single program can overwrite its
weight vector and legally consume the updated values on its next iteration.
The guard is evaluated on device and the same binary supports both paths.

## Experiment

Run from this checkout with a local build and an unused output directory.

```sh
source ../.venv-semantic/bin/activate
make
python experiment_notes/semantic_candidate_experiments/rmsnorm_drf_experiment.py --output /tmp/drf-study
```

Three variants share the same kernel body, inputs, outputs and launch domain.
The baseline is the current branch with the inference disabled. The second
enables only race-freedom inference. The third gives only gamma an explicit
immutable contract as a control. The driver verifies identical baseline and
inferred TTIR, checks the positions of weight loads in TTGIR, and checks
BF16 outputs and FP32 reciprocal RMS bitwise at each matching launch against
baseline and numerically against FP64 math. It also checks input integrity,
output guards and masked boundaries with one program and with idle programs.

The fixed comparison uses four warps. The tuned comparison screens four
and eight warps at one and four programs per SM and one program per row,
also including the fixed grid when different. Each variant independently
chooses its fastest median on seed 3. Those choices are frozen for seeds
0, 1 and 2. The reported ratio is the median of the three baseline/candidate
ratios. Each timing uses 15 shuffled rounds of warmed CUDA graph replay with 64 calls
per graph. Compilation, selection, allocation, host dispatch
and provider integration are excluded.

## Results on NVIDIA B200

The first run measured 0.988×, 0.990× and 0.897× after tuning at
4096×1024, 4096×4096 and 16384×4096 respectively. To check the gaps between
grid choices, the follow-up added five, eight and sixteen programs per SM,
two-warp launches and a new 8192×2048 case. It screened on seed 13, then
confirmed on seeds 10, 11 and 12. Reproduce it with the following command.

```sh
python experiment_notes/semantic_candidate_experiments/rmsnorm_drf_experiment.py --expanded --seeds 10 11 12 --output /tmp/drf-expanded-rerun
```

| BF16 rows × width | Fixed grid | Fixed DRF | Tuned baseline → DRF (µs) | Tuned DRF | Tuned explicit immutable |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096 × 1024 | 592 | 0.983× | 3.023 → 3.088 | 0.979× | 0.968× |
| 4096 × 4096 | 592 | 1.090× | 7.896 → 7.881 | 1.002× | 1.007× |
| 16384 × 4096 | 4736 | 0.901× | 40.825 → 45.873 | 0.890× | 0.895× |
| 8192 × 2048 | 592 | 1.033× | 7.836 → 7.858 | 0.999× | 0.998× |

Ratios above one favor the transformation. The proof recovered the intended
hoist in every tested specialization. For 4096×4096 the initial and expanded
fixed comparisons agree within 0.2 percentage points. The expanded baseline
chooses 2368 programs, the inferred and explicit variants choose 740, all at
four warps. Those choices erase the fixed-launch advantage.

At width 4096 and four warps the baseline uses 70 registers per thread, the
inferred path 91 and the explicit control 93, with no reported spills.
The explicit control has no second-reader branch and also regresses for
16384×4096. Removing the guard alone seems unlikely to fix the regression.
These runs do not isolate the cost of occupancy or cache effects. A useful
next step is to include the original kernel as a selectable alternative when
tuning launch parameters. A single-trip program cannot amortize a hoist.

The baseline here includes this branch's global dependence guard. The
[earlier B300 study](../licm_profitability_final/findings.json) predated
that guard and used different generated schedules. Its speedups are not the
baseline for this experiment.

## Validation and artifacts

- [Timing summary and launch choices](summary.json), [initial samples](confirm/results.json.gz)
  and [expanded samples](expanded/results.json.gz) include both favorable and
  unfavorable shapes. Each phase also has an environment record with source
  and native-library hashes and two masked boundary records. The initial
  [driver snapshot](initial_driver.py.gz) predates the expanded option.
- The four-warp, width-4096 [baseline](original.ttgir.gz),
  [inferred](drf.ttgir.gz) and [explicit](immutable.ttgir.gz) TTGIR show
  the two branches and weight-load placement. The driver regenerates the
  full assembly tree.
- The local build used LLVM with assertions enabled and PyTorch 2.14.1+cu130
  with this Triton 3.9 checkout in place of its packaged 3.8 dependency.
  [15 lit files](lit.log) and [426 runtime tests](runtime.log) passed.
  The new tests exercise zero trips, inactive programs, legal updates with
  one reader, PID-dependent addresses and masks, a mixed read-only/writable
  allocation, and rejection of synchronization and unsupported control flow.

```sh
make
(cd build/cmake.linux-x86_64-cpython-3.12 && ninja triton-opt && lit -j 4 -v test/Triton/ test/TritonGPU/loop-pipeline-cuda.mlir)
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
```
