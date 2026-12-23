# Repeated loads in Inductor kernels

[Follow-up timings](../work_screen_final/README.md#reusing-one-nonvolatile-load)
measure the within-load opportunity below. The two forward GroupNorm
configurations and one INT4 GEMM sped up with identical outputs. The
separate question of reuse across a reduction remains open.

Four of 49 generated definitions triggered `unresolved_reuse` in
[work_screen.py](../../work_screen.py), each in one compiled variant. All four
retain repeated global loads on SM100. The 18 `load_reuse/rejected/no_contract`
events cover **six extra TTGIR loads** because the pass revisits these sites.
Only the two in RMSNorm backward have no intervening global write.

The keys below are prefixes in [index.json](index.json). Each row repeats the
same TTGIR pointer, layout, mask and padding. PTX uses the same address and
predicate registers on each read. The last column counts the corresponding
128-bit `LDG` instructions from `nvdisasm -c`, excluding unrelated loads.

| Variant | Operation | Repeated TTGIR pointer | Intervening stores | SM100 vector loads |
|---|---|---|---|---|
| `1e2e94ee20` | RMSNorm backward | `%tmp0_9`, `%tmp3_13` | None | 4 then 4 |
| `5fdb04e49a` | RMSNorm forward | `%tmp0_9` | Inverse RMS | 2 then 2 |
| `3bba5d8043` | GroupNorm + SiLU | `%tmp0_13` | Mean and reciprocal standard deviation | 4 then 4 |
| `d784f5053e` | Cross-entropy log-softmax | `%tmp0_9` | Log of exponential sum, then maximum | 8 then 8 then 8 |

In RMSNorm backward, PTX reads `%rd3` through `%rd6` twice under `%p1`.
SASS uses the same four addresses in R36, R34, R30 and R32 under `@!P0`
at offsets 0x280–0x2d0 and 0x6c0–0x710. The eviction hint changes from
`evict_last` to `evict_first`. Load equivalence currently compares this
attribute. A same-thread reuse rule could keep the first hint for ordinary,
nonvolatile reads across the reduction. Check register pressure before
enabling it. The other three kernels write scalars through separate arguments.
An argument can alias the input within a single program even if execution is
race-free. Reuse there requires a separate proof that the writes miss the reads.

## Repeated elements of one load

A separate scan of all 67 variants found identical LLVM inline-assembly
`ld.global` calls, including operands and debug location, in 12 variants of
9 definitions. Only three retained the full PTX load count in SASS. All
three come from the GroupNorm graph. For example, `3bba5d8043` indexes scale
and bias by `(index // 1024) % 64`. Each of eight PTX addresses `%rd9` through
`%rd16` appears four times under `%p1`. The cubin retains all 32 scalar loads
at 0x1e20–0x2140. There are 24 repeated scalar loads in this variant, six in
`cb7ef6022c` and two in the pooling gradient of `65643cbcc5`. The variant
`1c1e631ac0` shrinks from 44 PTX global loads to nine in SASS.

The compiler could deduplicate identical, nonvolatile elements within one
load when the masks and padding agree. This needs no inter-argument alias
proof. These are static counts over compiled candidates. They establish
neither which variant ran nor a runtime gain.

## Comparing the expanded corpus

The [LLVM and SASS screen](../../work_repeated.py) checked the 1,307 baseline
variants in [the machine-code study](../work_screen_final/). The first filter
requires the entire LLVM inline-assembly call after the assignment to match
within one function, including the debug metadata ID. The second filter
requires at least one such pair on consecutive LLVM lines. The final filter
retains kernels where the count of PTX `ld.global` equals the count of SASS
`LDG` instructions, excluding asynchronous copies.

| Sample | Variants | Same LLVM call | Adjacent pair | Adjacent pair and equal counts |
|---|---:|---:|---:|---:|
| TritonBench and operator library | 1,182 | 84 | 48 | 1 |
| Inductor | 67 | 12 | 7 | 3 |
| External | 58 | 1 | 0 | 0 |

The first filter covers 15 of 186 source definitions. Of its 97 variants,
61 have fewer loads in SASS, 20 more and 16 the same. Matching totals can
hide unrelated transformations. The narrow filter will miss partially
merged loads, reordered calls, and equivalent expressions with different
SSA names or debug locations. Calls separated by a branch or store can
require distinct reads. For example, AITER's token gather (`258b52ebec`)
has 112 repeated LLVM calls across eight groups of loads with intervening
output stores. Reuse would require checking aliasing.

The four variants that passed all filters have repeated reads in the
disassembly. The three Inductor cases are described above. The fourth,
TritonBench INT4 GEMM (`67a4ce7c5c`), processes one row with a 16-row
tile. The [two archived forward launches](../corpus_final/operators/capture.json.gz)
both have M = 1, N = 1,280 and K = 8,192. The even and odd A pointers are
broadcast over 16 rows. In the K loop the two loads expand to 16 identical
LLVM calls each. From offset 0x1370 through 0x16d0, SASS has 16
`LDG.E.U16` reads from `[R56.64]` guarded by `@!P0` and 16 from
`[R56.64+0x2]` guarded by `@!P1`. No intervening instruction changes
either address or predicate. This leaves 30 repeated scalar loads in the
loop body, with 32 K tiles for this input. Register reuse within each
nonvolatile load is worth testing here. These instruction counts cannot
establish excess DRAM traffic or elapsed time.

The [screen records](repeated.json) include one-based LLVM line groups and
PTX and SASS counts. Run `python work_repeated.py` from the experiment
directory to verify summary counts offline. To rebuild on the same machine
with the compiler caches present, run

```sh
python work_repeated.py --output /tmp/work-repeated-new.json \
    --cache /tmp/tbcold1 /tmp/testscold2 /tmp/opt-diagnostic-warm \
    "$HOME/.triton/cache" /tmp/work-inductor-main/triton /tmp/work-external-cache
```
