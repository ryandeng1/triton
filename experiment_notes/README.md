# Semantic optimization findings

## 2026-12-23 · Forwarding private global tiles in TTIR

The [opt-in CUDA pass and TritonBench results](semantic_candidate_experiments/results/forward_private_tiles/README.md)
show 1.11–1.22× for Jacobi singular values, 1.47–1.81× for thin SVD
and 1.12–1.63× for persistent GRU on a B200. These are ten new,
selected FlagGems cases. The pass changed zero of 1,182 earlier
TritonBench and triton_kernels inputs with unknown grid width.
Use `enable_drf_forwarding=True` only for data-race-free launches.

## 2026-12-23 · Which extra instructions matter outside TritonBench?

The [expanded B200 investigation](semantic_candidate_experiments/results/work_screen_final/README.md)
covers 1,307 compiled variants at 186 source definitions. Reusing equal
elements of one nonvolatile load gave 1.084× on a one-row INT4 GEMM and
1.030–1.043× on two Inductor GroupNorm variants in controlled PTX experiments.
Two separate searches found only four promising variants. On the INT4 shape,
switching from tiled matrix multiplication to a one-row Triton reduction
gave 28.5×. PyTorch's packed INT4 implementation beat that reduction on
all three held-out shapes. No compiler or profitability change was made.

## 2026-12-23 · Where the GPU waits after scratch relocation

[B200 profiles](semantic_candidate_experiments/results/scratch_profile_final/README.md)
showed a 15.9% drop in barrier waiting for row indexing across 36 pairs.
Batched matmul saved only 1.6 wait cycles per warp and had more dispatch
stalls. Over 90% of its sampled barrier waits occurred before the first
changed instruction. LayerNorm gradients had 12% more barrier waiting
despite executing fewer barriers. The optimization remains opt-in.

## 2026-12-23 · Reusing spare shared memory to avoid barriers

The [scratch allocation experiment](semantic_candidate_experiments/results/scratch_rename_final/README.md)
kept the shared-memory peak unchanged across 5,761 SM100 variants. Of 1,182
benchmark and library variants, 91 compiled with fewer barriers. They came
from six of 79 definitions, with 80 variants from one matmul definition.
On B200, row indexing ran about 1.5% faster and one batched matmul shape
ran about 0.5–0.8% slower. The two LayerNorm forward and two jagged softmax
examples had too little space for another aligned temporary. The experiment
remains off by default. Set `TRITON_RENAME_SCRATCH=1` to try it.

## 2026-12-22 · Why the compiler skipped optimizations

The [compiler decision census](semantic_candidate_experiments/results/optimization_census_final/README.md)
replayed 5,761 SM100 specializations from 118 source sites. Of the 79 sites
in TritonBench and triton_kernels, 22 needed a block-wide write-after-read
barrier before a reduction. At 17 sites, at least two reductions shared
an IR region. Two LayerNorm binaries show a barrier between
reductions that reuse the same 16-byte temporary. Test disjoint scratch
allocations first and let the existing barrier analysis check the result.

The software pipeliner discarded schedules on aliasing grounds at three
sites. Warp partitioning discarded schedules at two more. In 135 persistent
matmul variants, looking past the first unsupported assumption exposed a
second blocker in every case. The profitability model is unchanged.
The [reproduction guide](semantic_candidate_experiments/results/optimization_census_final/REPRODUCE.md)
includes offline queries, compiler tracing and controlled probes.

## 2026-12-22 · Prefetch across sibling loops and recurrences

The [expanded DRF prefetch pass](semantic_candidate_experiments/results/semantic_expansion_final/README.md)
can follow a pointer that starts at the same address in two programs and
advances by the same invariant stride. It also preserves loop-carried state
and can optimize a loop following a reduction. No frontend labels are needed.

Three of 214 archived specializations now qualify, but their original launches
had only one trip. On 40 targeted configurations across six upstream kernels,
31 had useful lookahead. On a B200, specific variants reached **1.127×** for
RMSNorm backward and **1.049×** for Hadamard–RoPE. The unchanged static selector
averaged **0.973×** with equal weight per family in both runs. Keep it opt-in.

## 2026-12-22 · Testing the frozen prefetch rule across kernels

The [corpus evaluation](semantic_candidate_experiments/results/corpus_final/README.md)
probed 214 specializations across TritonBench and triton_kernels. All produced
unchanged binaries. Cold candidate probes nearly doubled compiler time.

On a separate set of 52 configurations in three new upstream families, the
static rule averaged **0.989×** with equal weight per family. Timing the
shortlist reached **1.007×**. Every screened gain above 2% came from one LU
helper. All 21 extra-wave GroupNorm candidates lost, but a separate guarded
loop gained **1.062×** despite an extra wave in two runs. Keep the policy
opt-in and prioritize detecting ineligible kernels during baseline compilation.

The [reproduction guide](semantic_candidate_experiments/results/corpus_final/REPRODUCE.md)
describes launch collection, structural diagnostics, isolated benchmarks and
offline scoring. The original triangular solve and RWKV cases remain development data.

## 2026-12-22 · Predicting waves of loop participants

The [participation experiment](semantic_candidate_experiments/results/participation_final/README.md)
uses compiler-inferred program-ID ranges, the concrete grid and CUDA residency
queries to filter prefetch variants. On one B200 all 34 variants predicted to
add a wave of loop participants slowed down. The filter kept the fastest
measured choice in 66/66 cases. Counting the entire grid kept it in 52/66.

The experimental selector alone averaged **0.982×** against baseline.
Screening the surviving variants on replay-safe benchmark inputs reached
**1.019×** and chose the fastest in 62/66 cases. Keep the selector opt-in.
Equal wave counts give little evidence that prefetch will pay for itself.

## 2026-12-22 · Sharing the prefetch loop and measuring occupancy

The [shared-loop study](semantic_candidate_experiments/results/shared_body_final/README.md)
compares the baseline, duplicated loops and one guarded loop on a B200.
Sharing reduced machine code size by a median **44.5%** across the 20
transformed configurations. The largest slowdown coincided with running
out of room for all solver blocks to reside on the GPU at once. The
[batch sweep](semantic_candidate_experiments/results/shared_body_final/sweep.png)
reproduced the slowdown by adding one matrix to an unchanged kernel launch.

The shared loop beat the baseline by **1.088×** on FP32 N=95 K=8 when
tuning warp count alone. A separate 128-register cap made the baseline
faster than either prefetch strategy there. Keep prefetch opt-in and
include grid size and register use when tuning.

## 2026-12-22 · Selective prefetch across a real dependence

The [triangular solve experiment](semantic_candidate_experiments/results/partial_pipeline_final/README.md)
uses `enable_drf_prefetch=True` to prefetch individual replicated reads
while preserving dependent reads, stores and CTA barriers. The pass
checks that two programs actually enter the solver branch. Extra programs
that copy the matrix do not count.

On a B200, the unchanged FlagGems kernel gained up to **1.053×** over a
tuned baseline. The full FP32 case with eight right-hand sides regressed
to **0.773×** at one warp despite gaining **1.067×** at the provider's
four warps. A two-register payload budget did not fix the regression.
Keep the pass off by default and include the baseline when tuning.

## 2026-12-22 · Inferring ownership and carrying private updates across iterations

The [ownership experiment](semantic_candidate_experiments/results/ownership_final/README.md)
found 16 loops with a stable matching load, store and mask among 2,111
deduplicated loops with both ordinary loads and stores. The new opt-in CUDA
pass `enable_drf_promotion=True` proves when a program can keep its output
tile in the loop and write once. It needs no source annotations.

On a B200, the unchanged FlagGems `orgqr_kernel` gained **1.96–2.35×**
at the provider configuration on three shapes with multiple readers.
With one reader, the fallback ran at **0.99×**. Tuning both versions
independently gave **1.48–2.58×** across the four shapes. These are FP32
kernel timings. The [source survey](semantic_candidate_experiments/results/ownership_final/survey/README.md)
also identified 54 loops where an advancing input might be prefetched
while preserving a separate dependence.

## 2026-12-22 · Indirect reads and ordered routing maps

The [irregular access experiments](semantic_candidate_experiments/results/irregular_invariants_final/README.md)
extend `enable_drf_licm=True` to indirect reads and to groups of programs
that share a parameter. On a B200, the synthetic gather/scatter gains
**1.270×** even though every read interval overlaps the write interval.
Unchanged AITER recurrent gains **1.084×** at T1024 and regresses to
**0.827×** at T500. Both retain the original loop for a lone reader.

An independent source prototype exploits increasing valid destination IDs
in Transformer Engine MoE routing. Reverse compaction replaces a sort.
Across five shapes, all three map-building passes together gain
**1.041–1.441×** over the original sort and **1.016–1.037×** over a tuned
packed integer sort. Inferring this order across launches remains open.

## 2026-12-22 · Inferring independence for software pipelining

The [guarded pipeline experiment](semantic_candidate_experiments/results/drf_pipeline_final/README.md)
pipelines both head loops in unchanged FlagGems rotary embedding without
alias annotations. On a B200, assuming race freedom yields **1.759×** for
FP32 T128 and **1.585×** for BF16 T1024 against independently tuned baselines.
A runtime interval check recovers **1.741×** and **1.579×** with no
race-freedom assumption. Prefetching explains the large gain. Race freedom
simplifies the guard and gives little additional speedup on these layouts.
CUDA `dense_pipeline_stages=4` opts into the interval check. Add
`dense_pipeline_guard="drf"` to test the race-freedom rule.
The recurrent T500 case still needs a different proof.

## 2026-12-22 · Inferring stable reads from race freedom

The [replicated-read experiment](semantic_candidate_experiments/results/rmsnorm_drf_final/README.md)
hoists the weight load in unchanged persistent AITER RMSNorm without argument
contracts. CUDA `enable_drf_licm=True` assumes race freedom and generates a
runtime check for two active readers. A single program keeps the original
loop. On B200, BF16 4096×4096 gains 1.09× at 592 programs and four warps,
then measures 1.002× after independent launch tuning. The expanded four-shape
study finds no material tuned win and a 0.890× result at 16384×4096. The
explicit immutable control behaves similarly. The option defaults to off.

## Earlier studies

Consolidated 2026-11-09. Semantic information can improve Triton kernels when
it establishes a missing dependence, ownership, or value fact and enables a
profitable transformation. Reconstructing the compiler's own buffer protocol
often adds no useful information: releases may already follow the last use,
and smaller buffers can reduce overlap. The results do not establish a
fundamental limitation of Triton or a general benefit from assuming race freedom.

All GPU measurements below used an NVIDIA B300. Speedups compare the tested
variants and configurations; they are not model-level, strongest-provider, or
cross-device claims. Later confirmation runs used shuffled, interleaved CUDA
graphs and common physical output buffers, with unlocked clocks. Compare paired
runs rather than absolute timings across experiments.

| Experiment | Finding | Qualification |
| --- | --- | --- |
| Explicit TMEM release scheduling | 1.01–1.08× recovery | Controlled kernels with deliberately delayed releases. |
| Partial-lifetime TMEM packing | 512→256 columns; 1.047–1.093× on larger grids | No material gain at one CTA wave; restricted one-CTA/two-partition prototype. |
| Aref scheduling on real GEMM/attention | No changed binaries in the tested FP16/FP8 GEMMs or BF16 attention | Relevant releases already followed their last accesses; more recognition alone creates no scheduling slack. |
| Attention single buffering | Best baseline regressed 130.87→198.65 μs | A 1.205× gain on a slow fixed configuration disappeared after baseline tuning. Resource/overlap tradeoff; mechanism not isolated. |
| Faster attention implementations | Tritonbench 143.47 μs; Gluon 105.28; FA4 90.11 | Matched BF16 B2/H8/N4096/D128. The whole gap was not attributed to one semantic property. |
| Identity accumulator rescale elision | FA4 1.096×; manual Gluon port 1.050× | Same threshold-eight policy and exactly equal paired outputs/LSE. Threshold-zero elision was slightly slower; threshold-eight failed scale-four accuracy stress checks. |
| Typed score/probability storage reuse | D64 reservation 512→256; runtime 94.12→94.09 μs | Capacity rather than throughput benefit: another tile fits 512 columns instead of requiring 640. |
| LayerNorm backward, native private ownership | BF16 2.05×/1.59× at 4096×1024/4096; FP32 1.77×/1.42× | Matched FP32 scratch, original grid/reset/final reduction, tuned locked baseline and fixed candidate configurations. Torch native is faster at width 1024. Exact permitted-serialization checks pass; separate BF16 mathematical accuracy limits remain. |
| Shared global-memory analysis and redundant-load reuse | LayerNorm weight loads 2→1; main cases within about 1%; spilling boundary 1.061–1.073× | 15 paired on/off records with identical source/contracts/ownership TTIR. FP32 width4096 slightly regresses. Reuses the same analysis as LICM; no broad new speedup claim. |
| Persistent AITER RMSNorm, native immutable-input contract | Forward 1.11–1.48×; backward 1.05–1.06× | Large-shape regression now profiled: occupancy falls while DRAM traffic barely changes. Resource guard declines measured losses, but also misses a held-out 17% gain. AMD-origin kernels compiled on NVIDIA. |
| FlagGems CTC, native immutable input across CTA barriers | Complete training-forward 1.021–1.024× at T1024/N64/U128; 1.047–1.053× at T256/N256/U64 | 139 source-study records and 51 rebuilt-native confirmations. Full saved alpha and loss checked; barriers retained. Most other cases gain 0–3%. Backward is excluded. |
| AITER recurrent delta rule, native alias-derived LICM | About 1.134× at upstream T1024/D128; 1.09× at larger decode; 1.056× at T500/D60 | Three of six cases improve; three are neutral/slower. Includes state reset, every timestep output and final state. New pointer provenance makes alias-only and immutable PTX identical. Supported long-T tests do not establish production prevalence. |
| Recurrent explicit loop pipelining | T500 1.214–1.216× after four-configuration tuning; T1024 and short decode regress | Three fresh seeds, reset included, full output/state checks. Adding LICM makes the best T500 pipeline about 3.3% slower. Historical source scheduling oracle; now recovered by automatic contract-licensed pipelining below. |
| Contract-licensed automatic pipelining and variant selection | T63 1.207–1.210×; T500 1.214–1.218×; LICM selected at T1024/larger decode; baseline retained at short decode/T2048 | Unchanged kernel body; same contracts across four variants/configurations; three fresh seeds, reset included, 204 validation records. Per-shape calibration, not a static profitability model. |
| Cross-kernel automatic-pipeline validation | Fixed stage2 policy: log-softmax backward 0.879–0.952×, FP32 rotary 0.840–0.843×, bilinear resize 0.656–0.854× | Five entry kernels/four families, 13 timed workloads and five boundaries. Neutral BF16 rotary choices have unchanged code; RMSNorm already requests stages. 625 validation records pass. |
| Pipeline slowdown controls | Stage3 recovers log-softmax 1.113–1.115×; stage4 recovers FP32 rotary 1.921–1.930× at fixed w2 launch; resize/RMS still lose | Stage2 gives one shared slot and little useful overlap. Deeper stages provide real lookahead. Resize adds 69% instructions without an occupancy decline. 126 validations/204 bitwise output comparisons pass; fixed-launch controls, not independently retuned speedups. |
| Integrated pipeline profitability selector | Log-softmax 1.115–1.130×; FP32 rotary 1.853–1.861×; BF16 rotary 1.524–1.537×; resize retains baseline | Cached runtime depth search with baseline fallback and separate confirmation; constant-proven zero/single-trip inference gate. Four workloads/three families, equal launch-tuning domains, three fresh seeds. 200 validations/305 bitwise comparisons pass. |
| LLVM argument-contract probe | Identical PTX, cubin and SASS in all nine attribute-on/off pairs | Audited readonly/no-capture/noalias attributes survive LLVM optimization, but global loads remain side-effecting inline PTX. No runtime timing of identical code. |
| Transformer Engine MoE unpermute backward | Native hoist 1.19×, 1.11×, approximately 1.00× | Best tested configuration per variant after bounded tuning; manual and contract variants matched machine code. |
| Producer-unique embedding backward | Source specialization 1.16–1.26×; frequency-scaled 1.41–2.18× | Includes dense zeroing and final copy. These historical timings used finite, non-subnormal BF16 gradients and predate the automatic proof pipeline below. |
| Unchanged FlagGems indexed updates, native Triton pass | Unique RMW 1.15–1.25×; initialized-zero 1.15–1.28× | Correct native transformation, but the ordering control below recovers essentially all of this gain while retaining atomics. Reset/count/conversion included. Gluon correctness also validated. |
| Embedding atomic-ordering control | Original→relaxed atomics 1.186× geometric mean; relaxed→native RMW 0.996×; relaxed→native zero 1.006× | 36 paired measurements. Changing only `sem="relaxed"` removes two CTA barriers and permits no-return reductions. Earlier attribution to uniqueness was too strong. |
| Native private-output ordering relaxation | 1.192× geometric mean with unique indices; 1.179× with fourfold repeated indices | 72 measurements; atomics retained, unchanged source, native/manual relaxed timings within 0.3%. Includes reset/count/conversion; no uniqueness or immutable-index contracts. |
| Four-way atomic ordering control | Original→relaxed 1.189×; original→acquire 1.150×; release→relaxed 1.070× | 36 paired cases. Acquire still uses `atom` and beats release's `red`; release also emits a GPU fence. Pure CTA-barrier cost remains unisolated. |
| Persistent FlagGems integer frequency counter | Uniform indices 1.54–1.76×; hot-32 indices 1.003–1.34× | 114 measurements, best tested block/grid per variant including nonpersistent launches. Native loop relaxation matches manual relaxed within 0.03% geometrically. Reset+count only; Cambricon-origin body on B300. |
| FlagGems unfold backward, private-output atomic relaxation | 1.300× geometric mean over 21 upstream benchmark inputs | All 18 actual JIT specializations transform; native/manual relaxed code agrees. Reset+accumulation only, excluding allocation, final dtype conversion and dispatch. One source kernel; no corpus-wide profitability claim. |
| Segmented-unique FlagGems scatter-add | Ordinary RMW 0.65–0.91× consumer ratio; known-zero stores about 1.00–1.03× | 96 screening and 26 confirmation cases. With topk producer included, known-zero gains stay below 0.5% on tuned shapes. Baseline already uses relaxed atomics; native expansion was not implemented. |
| Complete coverage and direct output writes | 1.40–2.30× over the previous unique-index implementation | Shared-output consumer ablation, including required initialization/conversion; bounded tuning over block sizes 128/256. Full permutations need one write launch; unique subsets need zeroing plus write. |
| Real embedding backward vs Inductor, frequency scaling enabled | 1.69–14.61× GPU speedup over the faster tested mode | Output-only graphs include arange/randperm generation. Inductor default and max-autotune-no-cudagraphs retain atomic-update/count work. External CUDA graphs give all variants the same timing protocol. |
| Same Inductor comparison, frequency scaling disabled | 0.58–1.05× GPU ratio; no general win | Inductor is often faster. Eliminating an atomic alone does not establish a profitable optimization; layout, fusion, launch count, and host overhead still matter. |
| Inductor internal CUDA-graph replay, frequency scaling enabled | No ordinary-call win: semantic FX takes 114–182 μs vs Inductor 104–173 μs | Three full-coverage producer graphs, three seeds; replay confirmed active. The current Python interpreter prevents the device savings from becoming an end-to-end improvement against this stronger baseline. |
| Mamba affine scan | 0.87–0.93× at representative state dimensions 4096/8192 | Gains of roughly 5–11× occurred only in small-state, low-parallelism diagnostics. Expanded tuning remained slower; some tiles exhausted shared memory. Reassociation required an explicit numerical allowance. |
| Uniform segment reduction | Cached host dispatch/discovery fell about 31.3→24.5 and 34.7→26.4 μs | Upstream already chose the specialized GPU kernel; the generic/uniform device ratio is not a new optimization. |
| TorchRec TBE immutable metadata | No improvement; identical PTX/executable code | Tested upstream and persistent grids. Immutable data does not make iteration-varying addresses invariant. |

The LayerNorm rewrite assigns each partial buffer and its contributing rows to
one owner, retaining two partial vectors in registers and removing locks and
intermediate partial traffic. The reconstructed harness retains the exact original
Tritonbench kernel AST, launch grid, reset and final reduction. It checks every
partial, DX, final gradient, count and lock against an independently evaluated
permitted original serialization, including first assignment and original
new-plus-old order. Fresh source validation covers 96 tuning configurations,
21 confirmations and 15 boundaries; source BF16 gains reproduce at 2.02×/1.83×.
The subsequent native study has 30 records and preserves that serialization.
Some BF16 cases fail the separate historical
absolute-0.01 FP64 mathematical diagnostic in both versions; none was dropped or
given a wider tolerance. FP32 cases pass. Program refinement does not establish
universal training accuracy. Historical timings remain separately identified.

Attention identity elision assumes finite scores/accumulators; changing the
softmax shift policy is a separate transformation. Storage reuse additionally
needs physical-region, generation, initialization, and asynchronous
operand-completion proofs. Ordering accesses
alone does not preserve a value overwritten before its final read.

The implemented [semantic-contract frontend](../python/triton/experimental/semantic_contracts/backend.py)
now connects producer facts to optimization:

- It derives index uniqueness from producers such as `randperm`, propagates it
  through supported transformations, and invalidates it on aliasing writes or
  unknown effects. It never infers uniqueness from example tensor contents.
- Fresh output allocations establish alias groups; native LICM derives input
  read invariance from memory effects without a manually asserted immutable flag.
- Uniqueness plus bounds and cardinality proves complete destination coverage.
  The unique writer removes FP32 scratch/conversion, and complete coverage removes
  initialization: **one launch for full permutations, two for unique subsets**.
  Padding owners explicitly write zero. Unknown or mutated indices retain the
  original fallback. Floating-point edge cases are covered.
- The same proof now specializes real `aten.embedding_dense_backward`, including
  graphs captured from `torch.func.grad(F.embedding)`. It preserves PyTorch's
  non-flushing arithmetic separately from the owned operator's atomic arithmetic.
  Unsupported shapes/layouts/devices or unaudited PyTorch revisions fall back to
  the original framework operator.
- RMSNorm calibration selected hoisting at 4096×1024 (4.72→3.51 μs) and baseline
  at 31×137 and 16384×4096. These are first-use variant-calibration timings.
  That FX implementation passed **198 runtime tests** and **78 seeded benchmark
  measurements** at its recorded revision. Its native validation passed 14
  compiler tests; the subsequent native phase below adds compiler code and tests.

This remains a fixed-metadata FX prototype with two owned operators and a bounded
real ATen consumer on NVIDIA CUDA. It has no autograd formulas for the owned ops
or general `torch.compile`/torch-mlir integration. General attention transformations remain unimplemented. A separate bounded
native LayerNorm ownership proof is now implemented, as described below. Propagating
uniqueness into Inductor before embedding decomposition could remove frequency
counting and avoid a separate FX interpreter. The following experiment instead
tests the compiler opportunity directly in Triton/Gluon. No TLX CLC or multi-CTA
work-queue experiment was run.

The new [native indexed-update pass](../lib/Dialect/Triton/Transforms/SpecializeIndexedUpdates.cpp)
consumes argument contracts through a [guarded launch interface](../python/triton/experimental/semantic_contracts/native.py).
The caller supplies an immutable, globally unique bounded index prefix, disjoint
private initialized output, and exact launch dimensions. The compiler derives
destination injectivity from the actual address expression and masks, checks
integer overflow and memory effects, and replaces eligible f32 atomics with
masked load/add/store. Optional positive-zero initialization removes the load.
Explicit FTZ addition preserves the existing atomic arithmetic, including signed
zero and subnormal behavior; NaN payloads are not guaranteed. Kernel source bodies
remain unchanged. This is an opt-in CUDA pass, also connected to Gluon lowering.

The native experiment establishes uniqueness using a `randperm` producer; the
low-level interface takes explicit caller contracts rather than automatically
discovering that producer. It supports one CTA per logical program and a bounded
scalar-index row-update pattern. Unsupported IR or missing contracts retains
atomics. Runtime guards check the bound tensor, tracked mutations, metadata,
storage overlap and launch geometry; raw device writes and the initialization
promise remain caller obligations. Duplicate-index embedding workloads do not
qualify. Counting kernels, loops, arbitrary scatter expressions, and launch
elimination are outside this pass.

The original six shape/mode groups gained **1.185× geometrically averaged** from
unique RMW and **1.195×** with initialized zero, matching manual rewrites within
1%. A subsequent 36-case control changed only the original atomic's ordering to
`relaxed`, retaining atomics and all reset/count/conversion work. That recovered
**1.186×** on its own. Relative to this stronger baseline, native RMW measured
**0.996×** and native zero **1.006×**. Thus the original result establishes legality
of atomic removal, but does not establish meaningful performance benefit from
uniqueness. The ordering change removes two block barriers and enables no-return
`red` instructions. A subsequent four-way control measured original→acquire
**1.150×**, original→release **1.112×**, and original→relaxed **1.189×** over 36
matched cases. Acquire retains `atom` yet beats release's `red`; SASS shows release
also adds `MEMBAR.ALL.GPU`. Thus instruction family alone does not explain the
gain, and these controls still do not isolate pure CTA-barrier latency. The larger
historical frequency-scaled gains also removed counting work.

The second native candidate was unchanged FlagGems `scatter_add_2d_kernel`, using
row-wise topk/sort to establish uniqueness within each row while allowing repeated
index values across rows. Manual load/add/store regressed roughly **10–55%** at
the four tuned shapes. Known-zero stores gave at most **3%** consumer improvement
and less than **0.5%** with topk included. Both variants included initialization;
BLOCK 32/64/128/256 and LOOP 1/2/4 were screened. Exact outputs, unwritten positions,
changed inputs/producers, and an additional full-width sort control passed.
This baseline already uses relaxed atomics. The performance gate failed, so no
segmented compiler analysis or public API was added.

That weaker ordering proof is now implemented as a separate native
`triton-relax-private-atomics` pass, exposed through
[`compile_private_atomic`](../python/triton/experimental/semantic_contracts/native.py).
The caller promises initialized output and no access from outside the invocation.
The compiler derives the absence of an observable synchronization role: ordinary
reads are disjoint from its private output, atomic old values are unused, and no
other writes, calls, or unknown effects are allowed. It keeps the atomic and changes
only its ordering. No uniqueness, immutable-index, bound, grid, or zero facts are
required by the native proof. Input contents and objects may change between
guarded launches. Both native passes now reject private/called helper functions,
whose callers could introduce effects outside the inspected body.

On unchanged plain/scaled FlagGems kernels, 72 measurements show **1.15–1.26×**
speedups: geometric means **1.192×** for unique indices and **1.179×** for shuffled
fourfold repeats. Native and manual relaxed variants match within **0.3%**. All
retain atomics; the transformed TTIR body changes only ordering, and representative
PTX replaces two barriers plus `atom.acq_rel` with barrier-free `red.relaxed`.
Duplicate correctness uses exact small-integer contributions; ordinary BF16
gradient checks use a derived FP32 summation-error bound against FP64 references,
allowing valid atomic serialization differences. Fourfold repeats are a controlled
collision workload, not a claim about every training-index distribution.

The new extension accepts multiple **i32 additions** to one private output,
including nested `scf.for` loops without carried state. Addition modulo 2^32
preserves the final result independently of ordering. Floating-point loops and
multiple sites remain unsupported: acquire/release ordering can constrain their
observable rounding outcomes across locations. Dynamic loop bounds, zero trips,
collisions, masks, overflow, and whole-function rejection are tested in Triton and
Gluon. Ordinary input accesses must be defined, as in the original program; no
immutability between invocations is required.

On the unchanged FlagGems persistent frequency counter, **114 measurements** across
three sizes, two collision distributions, block sizes 256/512 and persistent/full
grids give best-tested speedups **1.76×, 1.54×, 1.61×** for uniform indices. With
only 32 hot destinations they fall to **1.34×, 1.05×, 1.003×**: contention limits
the opportunity. Native/manual relaxed timings agree within **0.03%** geometrically.
These include output reset and counting only, not complete embedding backward.
The Cambricon-origin source body was compiled directly on B300; this is not a
comparison against FlagGems' NVIDIA dispatch or a tuned histogram library.

The RMSNorm profitability follow-up covers **22 configurations × three seeds**,
plus eight Nsight Compute profiles. At 16384×4096/grid4736, hoisting changes
achieved occupancy **40.51%→29.04%** and eligible warps/scheduler **0.65→0.38**,
while DRAM reads remain approximately **134.23 MB**. Repeated weights were already
cached. Grid592 avoids the occupancy loss and the regression. A predeclared guard
declines spills or reduced residency unless all launched CTAs fit the optimized
resident capacity. It rejects all held-out >2% losses but also declines a 17% gain.
[`compile_immutable_licm`](../python/triton/experimental/semantic_contracts/native.py)
implements this heuristic after compiling both variants, where actual resource
use is available. It is separate from FX timing calibration, requires explicit
immutable-input contracts, and cannot guarantee profitability.

The pinned FlagGems/Liger/AITER/Transformer Engine AST survey finds **311**
default-order, syntactically unused atomic-add sites (**274** after exact-body
deduplication), including **75** inside loops. It also finds **250** invariant
load/loop pairs with a store in the loop (**233** after deduplication), checking
address, mask and `other`, not just pointer roots. These are source candidates,
including platform-specific code and helpers, rather than proven legal or
profitable transformations. The Liger general-path scalar-load miss is not a
production plain-backward opportunity: its fast plain path already hoists it.

The subsequent [FlagGems funnel](semantic_candidate_experiments/results/semantic_funnel_final/README.md)
retains every one of the 91 generic atomic sites and 62 LICM load-loop pairs,
covering 93 distinct functions. Static analysis resolves caller paths for 92,
direct test references for 75 and benchmark references for 45; runtime backend
dispatch remains unverified. Only the new `unfold_backward` pilot has undergone
contract review in this funnel, with the other 92 explicitly unreviewed. Missing
links and unattempted compilations are not legality rejections. This establishes
an auditable inventory, not the requested corpus-wide profitability distribution.
The pilot's fresh, zeroed output licenses the existing private-atomic pass
without an unordered-reduction contract. All 18 actual JIT specializations
transform across 21 upstream shape/dtype inputs, with 1.300× geometric mean
speedup for reset plus accumulation. Value-one/divisibility specialization,
pointer alignment and default launch options are copied from the original JIT
warmup. Exact integer collision and FP64 summation-bound checks pass. The earlier
generic-scalar pilot is retained separately; final conversion, allocation and
runtime dispatch remain outside both timings.

Two analysis gaps are now closed in native Triton LICM. Explicit immutable global
inputs may move across existing CTA barriers, retaining masks, entry guards and
all barriers. This recovers the manual CTC hoist on unchanged training-forward
source. Alias-only contracts still conservatively reject barrier-bearing loops.
Pointer provenance now follows bounded `scf.for` backedges derived from their own
carried pointer, including nested loops. This proves AITER's ordinary stores
cannot clobber its invariant parameters: alias-only and immutable binaries match
exactly on all six post-build cases. Advancing addresses remain variant;
root-changing/cross-carried pointers and unknown operations are rejected.

AITER also exposes the current profitability limits. The residency heuristic
accepts all three negative cases. At T500, both native and manual code hoist the
loads and dependent negative exponential, but manual gains about 14% versus
native's 6%. A later isolated manual `other=0` versus undefined control produces
identical executable bytes at BV16 and BV32, while native and manual code still
differ. That control does not explain or resolve the historical gap. The long-T workloads are exact upstream
test shapes; a malformed legacy decode benchmark branch was not used as an
equivalent baseline, and chunked prefill remains a stronger algorithmic candidate.

The [LLVM probe](semantic_candidate_experiments/results/llvm_contract_probe_final/README.md)
adds argument attributes before LLVM optimization without changing memory
instructions. All nine pairs produce identical PTX/cubin/SASS across T500 BV16,
T500 BV32 and the negative T2048 case, each with original, immutable and manual
source variants. Only disjoint modified allocations receive `noalias`; readonly
and no-capture follow an audited use/escape proof. Invocation-scoped immutability
does not license `!invariant.load`. This rules out the simple attribute-only
route on these cases, not a richer representation of global memory in LLVM.

The [loop-pipelining control](semantic_candidate_experiments/results/recurrent_pipeline_final/README.md)
changes only `range(T)` to `tl.range(T, num_stages=2)`, distinct from launch-level
stages. It initially regresses at fixed configurations, but a four-configuration
screen and three fresh seeds recover 1.214–1.216× at T500. Combining LICM gives
1.174–1.176× against original and is slower than pipelining alone. T1024 remains
about 0.966× and short decode 0.975–0.980×. The factorial comparison disables
contract load reuse uniformly: otherwise alias groups enable an additional
redundant-load elimination and cease to be equivalent to immutable-only LICM.
These archived source-oracle results are the control for the automatic implementation below.

A separate [global-dependence reproducer](semantic_candidate_experiments/results/pipeline_alias_probe_final/README.md)
found an actual correctness failure in the pre-guard compiler: with loop stages3,
the valid one-CTA recurrence `X[t+1,:] = X[t,:] + 1` prefetches row one before
iteration zero writes it. Stages1/2 pass the tested cases. The generated prologue
and wrong output agree, and an independent source/IR review confirms the missing
global RAW dependence. This requires dependence preservation or refusal to
prefetch; `num_stages` is not a no-alias contract. The archived reproducer predates
the native fix below; it is not an independently built upstream-release result.

The [native dependence guard](semantic_candidate_experiments/results/pipeline_guard_final/README.md)
now checks global read/write and store/store conflicts before NVIDIA pipelining
or warp partitioning, including explicit latencies and saved schedules. The
recurrence passes, as do 33 compiler tests and 319 selected runtime cases.
Compiler-created protocols require a prior proof and fresh provenance checks;
source synchronization, unknown effects and unresolved mixed descriptor accesses
conservatively decline. Some persistent pipelines therefore lose overlap until
stronger descriptor facts are available. AMD's separate pipeliner is unchanged.

[Automatic contract pipelining](semantic_candidate_experiments/results/contract_pipeline_final/README.md)
adds opt-in `contract_pipeline_stages=2` and independent `enable_contract_licm`
controls. With the same checked alias contracts on unchanged source, a four-variant,
four-configuration selector confirms T63 1.207–1.210× and T500 1.214–1.218× from
pipelining alone. It chooses LICM for T1024 (1.134–1.135×) and larger decode
(1.082–1.085×), and the baseline for short decode/T2048. All 204 output/state
validation records pass, including T=0. Calibration costs 4.2–10.3 seconds per
shape in this run and is excluded from steady-state timing. This is an experiment
selector, not a general runtime autotuner or static profitability guard. The prior
T1024 0.819× ratio compared pipeline-plus-LICM with LICM; LICM itself already gained
about 1.134×. The new semantic fact licenses motion; selecting useful motion still
requires performance information.

The [cross-kernel study](semantic_candidate_experiments/results/cross_kernel_pipeline_final/README.md)
finds no additional profitable family for this fixed two-stage policy. Five entry
kernels from four families cover 13 timed workloads and five boundary cases.
Log-softmax backward, FP32 rotary embedding and bilinear resize transform but lose
after independent baseline tuning; selected neutral BF16 rotary variants are
identical code. RMSNorm already requests two stages, so its auto switch is inert;
its within-contract LICM gains do not beat the fastest safe uncontracted controls.
All 625 variant validations and 1,000 bitwise output comparisons pass. The kernels
and compiler are unchanged, and the experiment is a bounded candidate study,
not a corpus-wide applicability rate.

The [slowdown investigation](semantic_candidate_experiments/results/pipeline_slowdown_final/README.md)
finds that stage2 uses one shared slot and issues the next copies after current
computation, adding staging with little useful overlap. At fixed launches, stage3
recovers log-softmax 1.113–1.115× and stage4 recovers FP32 rotary 1.921–1.930× at w2
(1.678–1.683× at the prior best baseline's w8). Resize still loses: profiling shows
69% more instructions, added shared traffic, similar L2 reads, and no occupancy
decline. One-iteration RMSNorm has no useful next iteration; its persistent control
also loses. Cache-policy controls do not rescue the losses. All 126 validations and
204 bitwise comparisons pass. These are scheduling controls, not a newly tuned
cross-kernel applicability claim. The earlier recurrent stage2 success also lacks
useful floating-point overlap; its code instead shows two eliminated layout
conversions and fewer repeated shared stores/barriers, a plausible benefit not
separately isolated. Profitability must consider staging and layout costs as well
as actual prefetch distance; the contracts already supply legality.

The [integrated profitability selector](semantic_candidate_experiments/results/pipeline_profitability_final/README.md)
now exposes `native.compile_pipeline`: same-contract depths 0/2/3/4, optional
independent LICM candidates, identical-binary pruning, and a 2% screening plus
separate confirmation margin. It caches one fixed-launch choice, preserves full
mutable backing storage during calibration, and rechecks metadata/grid/aliases
on calls. Native inference skips constant-proven zero/single-trip loops; explicit
source schedules remain authoritative. Against independently tuned baselines,
it selects log-softmax stage3 (1.115–1.130×), FP32/BF16 rotary stage4
(1.853–1.861× / 1.524–1.537×), and resize baseline (0.999–1.001×). All 200
validations and 305 bitwise comparisons pass. Launch configuration selection
remains in the experiment harness. Calibration costs 9–159 ms per measured plan
plus compilation and is excluded from CUDA-graph steady-state timing; uncaptured
host guard overhead is also excluded. This measured policy is opt-in, specific
to its calibration conditions, and does not override RMSNorm's source stages.

The new opt-in [private-reduction ownership pass](../lib/Dialect/Triton/Transforms/PrivateReductionOwnership.cpp)
recognizes IR roles rather than kernel names. Private initialized disjoint outputs,
zeroed locks/counts and bound scalar/grid facts permit it to prove disjoint rows
and assign owners to a two-FP32-partial lock/count protocol. It preserves the
original grid and one correlated per-group serialization, with no floating-point
reassociation license. Missing facts, overflow, observers and unsupported IR keep
the original kernel. The [guarded wrapper](../python/triton/experimental/semantic_contracts/native.py)
checks metadata, scalar values, storage overlap and launch geometry; initialization
and privacy remain caller promises. This is a bounded prototype, not a general
reduction or profitability analysis. Normal scalar arguments retain their original
specialization policy; exact-value facts are used for proof only. Native backward
measures 49.69→24.19 μs and 80.22→50.39 μs on BF16 widths 1024/4096. The manual
owner remained faster on some configurations: that native build reloaded an
invariant weight vector after the peeled first row and kept pointer setup live longer.
At the irregular 513×4097 boundary, native regresses 32.99→35.90 μs with spills
rising from 2 to 170. The load-reuse follow-up below removes the duplicated weight
read. A profitability guard for ownership remains unimplemented.

The shared [GlobalMemoryEffects analysis](../include/triton/Analysis/GlobalMemoryEffects.h)
now centralizes function-scoped argument provenance, alias groups, immutable
facts and ordinary memory-effect summaries. LICM uses it with its existing
legality checks. A second consumer in [LoopAwareCSE](../lib/Dialect/Triton/Transforms/LoopAwareCSE.cpp)
reuses earlier global loads across disjoint stores within the same block. All
pointer, type/layout, property and operand checks remain exact, except a bounded
AND-mask implication when both loads omit `other`. This handles LICM's added
loop-entry mask without speculating reads or changing defined inactive values.
The analysis does not infer initialization, privacy or freedom to remove waits;
unknown effects stay conservative, and summaries have explicit invalidation rules.

The new consumer runs through existing Triton and Gluon CSE pipelines. Gluon
still does not run Triton LICM, and native ownership remains Triton CUDA-only.
`enable_contract_load_reuse=False` disables the new consumer for controlled
comparisons while retaining contracts and ownership rewriting. Fifteen complete
LayerNorm backward on/off records preserve bitwise selected-serialization, state
and guard checks. All remove one of two weight loads, but main-case timings stay
within about 1%; FP32 width4096 is slightly slower. The irregular spilling case
improves 6.1–7.3%, with spills 170→164. Fewer loads are not a general profitability
proof. No new TLX or torch-mlir integration was added; allocation/host guards remain
outside these GPU timings.

Current [shared-analysis validation](semantic_candidate_experiments/results/shared_memory_analysis_final/validation.json)
passed `make`, **308 runtime tests** and **14 compiler test files**, adding 26
runtime and 29 compiler cases. The [previous native validation](native_extensions_validation_11_08.json)
and its performance measurements retain their original source/library fingerprints.

Retained evidence and reproducers:

- November 4/7 historical records: [controlled compiler work](summary_11_04.json),
  [real-kernel compiler work](summary_11_07.json),
  [attention](semantic_attention_summary_11_07.json), and
  [LayerNorm](layernorm_ownership_summary_11_07.json). Their original harnesses
  and raw artifact trees were already absent before this cleanup; embedded
  paths are historical provenance, not working reproduction links.
- [Candidate benchmark summary](semantic_candidate_experiments/results/summary.json)
  and its canonical analysis/timing reports preserve measured configurations,
  negative results, numerical limits, and source/compiler fingerprints.
- [Final proof-pipeline evidence](semantic_candidate_experiments/results/proof_pipeline_final/summary.json)
  retains the earlier implementation's code, snapshots, and validation logs.
  [Coverage and framework-consumer results](semantic_candidate_experiments/results/coverage_final/summary.json)
  record the subsequent direct-write optimization, full-producer timings, and
  ordinary-call overhead. The Python interpreter erases GPU gains in several
  small/medium cases; device timings are not ordinary-call or model speedups.
  [Inductor controls](semantic_candidate_experiments/results/coverage_inductor_final/results.json)
  compare output-only graphs, with 24 successful compiler builds and 36 seeded
  measurements, and retain bounded generated-code excerpts. The subsequent
  [internal-replay control](semantic_candidate_experiments/results/coverage_inductor_final/replay_control.json)
  supersedes ordinary-call wins against modes without internal replay.
  Historical speedups must not be attributed to a later implementation.
- [Native indexed-update evidence](semantic_candidate_experiments/results/native_indexed_final/summary.json)
  records the compiler proof, validation and six aggregate comparisons;
  [raw results](semantic_candidate_experiments/results/native_indexed_final/results.json)
  retain all 36 seeded measurements, source/compiler hashes and upstream AST
  audits. Representative TTIR/TTGIR/PTX and test logs are retained alongside them.
- [Ordering-control evidence](semantic_candidate_experiments/results/native_atomic_ordering_final/results.json)
  and its [instruction analysis](semantic_candidate_experiments/results/native_atomic_ordering_final/synchronization_analysis.json)
  supersede the earlier attribution of the native speedup to uniqueness.
  [Segmented scatter evidence](semantic_candidate_experiments/results/segmented_final/summary.json)
  retains the negative result, tuning screens, producer-inclusive confirmation,
  pinned source, and compact reproduction artifacts.
- [Native private-atomic evidence](semantic_candidate_experiments/results/native_private_atomic_final/summary.json)
  retains 72 paired measurements, proof scope, numerical checks, source/compiler
  hashes, representative IR/PTX and build/test logs. Earlier records retain their
  original compiler fingerprints and are historical measurements.
- [Four-way ordering control](semantic_candidate_experiments/results/atomic_fourway_final/README.md),
  [integer loop extension](semantic_candidate_experiments/results/private_atomic_loop_final/summary.json),
  [LICM profitability](semantic_candidate_experiments/results/licm_profitability_final/findings.json),
  and [pinned prevalence survey](semantic_candidate_experiments/results/semantic_survey_final/summary.json)
  retain current measurements, profiler evidence, compiled follow-ups and
  reproduction commands. Source counts are not measured optimization coverage.
- [CTC source study](semantic_candidate_experiments/results/ctc_licm_final/findings.json)
  and [native confirmation](semantic_candidate_experiments/results/ctc_licm_native_final/findings.json)
  retain complete training-forward controls and immutable/barrier legality checks.
  [AITER recurrent evidence](semantic_candidate_experiments/results/recurrent_licm_final/README.md)
  separates frozen immutable results from rebuilt alias-only validation.
  [Reconstructed LayerNorm evidence](semantic_candidate_experiments/results/layernorm_ownership_final/README.md)
  retains the exact original source, independent serialization oracle, numerical
  limitations, fresh tuning and separate native follow-up.
- [Shared-analysis load-reuse control](semantic_candidate_experiments/results/shared_memory_analysis_final/layernorm/README.md)
  retains paired feature-on/off measurements, exact program/state checks, resource
  changes and reproduction commands. The first application establishes a second
  consumer of reusable memory facts; its small main-case changes are not a new
  general LayerNorm speedup.
- [LLVM contract probe](semantic_candidate_experiments/results/llvm_contract_probe_final/README.md),
  [recurrent loop-pipeline controls](semantic_candidate_experiments/results/recurrent_pipeline_final/README.md),
  and [global-dependence reproducer](semantic_candidate_experiments/results/pipeline_alias_probe_final/README.md)
  preserve the earlier November 9 experiments and their original compiler fingerprints. The
  [atomic-ordering RFC](atomic_ordering_rfc.md) is a local draft proposing an
  advisory diagnostic and proof-based optimization, with no default change or
  automatic source fix. It has not been posted upstream.
- [FlagGems funnel manifest and pilot](semantic_candidate_experiments/results/semantic_funnel_final/README.md)
  separate complete source inventory from the one newly reviewed/measured kernel.
  Prior kernel studies remain separately recorded rather than silently counted
  as new funnel experiments.
- [November 9 evidence checks](followup_validation_11_09.json) verify aggregate
  counts, code equality and the earlier unchanged native-library hash.
  [Native guard validation](semantic_candidate_experiments/results/pipeline_guard_final/final_validation.json)
  and [automatic pipeline results](semantic_candidate_experiments/results/contract_pipeline_final/summary.json)
  identify the later rebuilt compiler and supersede the earlier no-native-fix status.
- [Experiment scripts](semantic_candidate_experiments/) and pinned `vendor/`
  sources/licenses remain. RMSNorm, MoE, irregular-kernel, and Mamba harnesses
  expose `--help`; analyses can consume newly generated reports.

From the Triton checkout with the local source build installed, rerun the current
integration examples into an unused output directory:

```sh
../.venv-semantic/bin/python experiment_notes/semantic_candidate_experiments/proof_pipeline_experiment.py --output /tmp/triton-proof-rerun
../.venv-semantic/bin/python experiment_notes/semantic_candidate_experiments/native_indexed_update_experiment.py --mode confirm --output /tmp/triton-native-indexed-rerun
```

Earlier cleanup removed overlapping prose, superseded runs, historical generated-code
copies, and caches. Selected raw timing reports remain to audit aggregate
statistics; their old assembly paths may point to pruned files. See
[cleanup.json](cleanup.json) for the retention policy and size accounting.
