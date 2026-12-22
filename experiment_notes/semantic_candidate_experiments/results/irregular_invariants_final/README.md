# Indirect reads and ordered routing maps

The [native analysis](../../../../lib/Analysis/GlobalMemoryEffects.cpp#L147)
now finds groups of programs with identical reads, including a second
load whose address depends on an earlier integer load. A separate source
prototype uses the ordering imposed by a prefix sum to eliminate a sort.
All measurements used the same local Triton 3.9 build on one NVIDIA B200.

## Race freedom when address intervals overlap

CUDA `kernel[grid](*args, enable_drf_licm=True)` opts into the
[loop transformation](../../../../lib/Dialect/Triton/Transforms/LoopInvariantCodeMotion.cpp#L119).
The caller assumes a race-free execution and defined values for active
integer metadata reads. The compiler checks the program structure and
participation conditions. It cannot establish initialization or detect races.

Consider two programs with identical active index reads. An ordinary
write to any of those bytes would conflict with a read in a different
program. With no inter-program synchronization, race freedom therefore
implies the index values are stable. Both programs now compute the same
gather addresses. Repeating the argument proves those gathered bytes
stable, even if the kernel writes other parts of the same array.

The analysis tracks equality along one program ID axis at a time. Other
coordinates may select different data. It does not infer equality of
loop-carried values, addresses that depend on the chosen ID, or masked-off
integer results without a known common fallback. A mask must itself be
shared to move the read. The compiler follows straight-line dependencies
before the first store or nested region. It excludes volatile operations,
atomics, barriers, unknown effects, multi-CTA programs and nested loops.

For a persistent loop starting at the program ID and stepping by grid size,
the fast path requires grid size and row count above one and an active
program. For a common zero-based unit-step loop, two programs in the same
group must see the same bound above one. Both versions yield the original
loop results. The branch guards the entire calculation, including index
arithmetic. Existing RMSNorm results describe the earlier masked variant.

### Synthetic lookup and scatter

The [benchmark](../../indirect_drf_experiment.py) broadcasts a gathered
128-element lookup vector to 512 rows in each of 32 groups. A fresh random
permutation partitions one FP32 allocation into lookup slots and scatter
destinations. Every destination has one writer. The compiler receives
neither the permutation history nor any alias attributes.

For every group and every output row we checked the intersection of the
smallest address intervals covering the lookup and the writes. Even the
smallest intersection across the four seeds covered **1,883,800 elements**.
A single interval comparison must decline every row. An exact index-set
test or a trusted proof from the permutation producer could also establish
disjointness. Neither alternative was timed here.

| Implementation | Programs per group | Warps | Median µs |
| --- | ---: | ---: | ---: |
| Original loop | 512 | 4 | 16.782 |
| One row per program, loop removed | 512 | 4 | 16.403 |
| Automatic DRF hoist | 16 | 4 | 13.198 |
| Manually cached lookup | 16 | 4 | 13.149 |

The inferred version gained **1.270×** over the tuned loop and **1.244×**
over the separate loop-free control. TTIR is identical between original
and DRF at matching launch settings. TTGIR shows the index and value
loads before the fast loop, the destination load inside, and all three
loads in the fallback. The best persistent baseline used eight programs
per group. Holding that configuration fixed gave a more variable
1.304–1.750× across seeds.

We screened 1, 2 and 4 warps and 8 through 512 programs per group in
powers of two. The loop-free control requires 512. Each replay writes
the same values without modifying the lookup entries. All 87 validation
runs matched the complete allocation and preserved both index arrays.
Permutation generation and validation are outside the device timings.

### Unchanged AITER recurrent update

The [driver](../../recurrent_drf_experiment.py) uses the
[pinned kernel](../recurrent_licm_final/kernels.py) with four launch
configurations. For a fixed batch and head, programs differing along y
own different value columns and read the same `A_log` and `dt_bias`.
This lets the compiler move both loads and the dependent exponential
before the timestep loop. The indexed final state update remains in place.
This case tests grouped readers and loop-carried state. The scalar reads
themselves have direct addresses.

| Case | Baseline µs | DRF µs | DRF speedup | Explicit alias speedup |
| --- | ---: | ---: | ---: | ---: |
| T1024, D128 | 751.904 | 693.768 | 1.084× | 1.099× |
| T500, D60 | 431.792 | 522.336 | 0.827× | 1.055× |

T500 slowed even at matched tile width 16 (0.892×). There the baseline
used 104 registers per thread, DRF used 128 and explicit alias LICM used
106. None spilled. The versioned loop changes generated code and resource
usage. These observations alone cannot attribute the loss to registers.
The feature stays off by default. Include the original kernel in any
profitability search. This experiment concerns hoisting, independently of
the dense software pipeline.

Each call resets the active state. All 96 checks passed the prior FP64
reference tolerances for every timestep and the final state, preserved
guard regions and inputs, and matched the baseline at the same configuration.

## An invariant independent of race freedom

The [MoE experiment](../../te_compaction_experiment.py) exploits a fact
from the producer of the [Transformer Engine routing map](../../te_kernels.py#L76).
Prefix counts assign consecutive destination ranges in expert order.
For a given token, surviving destination IDs strictly increase with expert ID.
Capacity drops replace some entries with -1 and preserve this ordering.

For example, the row `[3, -1, 18, 24]` has three valid entries.
Writing each valid entry to `count - inclusive_prefix(valid)` produces
destinations `[24, 18, 3]` paired with experts `[3, 2, 0]`. This matches
the descending sort. The multiwarp version synchronizes after reading
the row before overwriting it.

| Tokens / experts / routes | Last pass vs original | Last pass vs packed sort | All passes vs original | All passes vs packed sort |
| --- | ---: | ---: | ---: | ---: |
| 1024 / 16 / 2 | 1.150× | 1.073× | 1.041× | 1.016× |
| 512 / 16 / 4 | 1.111× | 1.052× | 1.044× | 1.017× |
| 256 / 16 / 8 | 1.114× | 1.076× | 1.044× | 1.026× |
| 4096 / 64 / 4 | 1.590× | 1.084× | 1.135× | 1.019× |
| 4096 / 128 / 8 | 3.119× | 1.159× | 1.441× | 1.037× |

Most of the large improvement over the original implementation is also
available by packing each destination and expert into a single int32 sort
key. This control checks for overflow and needs distinct valid destinations,
but can sort them in arbitrary order. At 128 experts the three-pass times
were 22.656, 16.256 and 15.712 µs for original, packed and compact.

This is a source prototype. Both the original sort and the two replacements
use the same first two passes, with explicit zero for masked workspace
loads in pass two. The experiment assumes binary routes, representable
counts and offsets, separate buffers and no intervening mutation. All 330
direct checks matched an integer oracle, including unused slots, empty
tokens, capacity drops and partial blocks. Each implementation was tuned
over 1, 2, 4 and 8 warps separately for the last pass and the full map.
Route generation, input restoration and downstream consumers are excluded.

## Next experiments

1. Propagate increasing valid positions from a verified prefix-sum producer
   across a graph edge. Discard the fact on potentially aliasing writes or
   unknown calls. Compare a fused consumer against the packed sort baseline.
2. Track exact multiplicity through repeating a unique index set and
   permuting it. A known frequency could eliminate histogram construction
   for frequency-scaled embeddings while keeping colliding updates atomic.
3. Prove sparse disjointness from complementary slices of a permutation.
   This can license the lookup hoist even for a single reader. Test mutations,
   aliased views and duplicate indices before relying on that property.

## Reproduction and records

Each study screens on one seed, freezes its choices and confirms on three
fresh seeds with interleaved CUDA graphs. Ratios are medians of paired
round ratios, then medians over seeds. Times are medians of per-seed
medians. Compilation, tuning and Python dispatch are excluded.
The environment used PyTorch 2.14.1+cu130 with the local Triton 3.9 build
in place of PyTorch's declared Triton 3.8 dependency.

Run from the checkout with unused output directories.

```bash
make
pytest -s --tb=short python/test/unit/runtime/test_specialize.py python/test/unit/language/test_pipeliner.py
(cd build/cmake.* && ninja triton-opt && lit -j6 -v test/Triton/ test/TritonGPU/)
cd experiment_notes/semantic_candidate_experiments
python indirect_drf_experiment.py --output /tmp/lookup-new
python recurrent_drf_experiment.py --output /tmp/recurrent-new
python te_compaction_experiment.py --output /tmp/compaction-new
```

See the [lookup and routing summary](summary.json), [recurrent summary](recurrent_summary.json),
[environment](recurrent_environment.json), [selected compiler IR](code/),
[437 Python tests](runtime.log) and [153 compiler tests](lit.log).
The compressed JSON files contain the raw samples, order and validation data.
