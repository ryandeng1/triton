# Loop ownership and mixed traffic

These are syntactic candidates. No kernels were executed. The survey supplies no proof of legality, execution frequency, missed optimization or profitable speedup.

## Counts

| Category | All | Deduplicated |
|---|---:|---:|
| jit | 13716 | 10858 |
| loops | 9184 | 8106 |
| loads_and_stores | 2417 | 2111 |
| same_address | 566 | 489 |
| same_advancing | 529 | 460 |
| same_unknown | 9 | 5 |
| same_stable | 39 | 31 |
| stable_matched | 23 | 16 |
| possible_owner | 12 | 7 |
| replicated_read | 301 | 252 |
| different_roots | 1991 | 1752 |
| mixed | 291 | 248 |
| mixed_promotion | 3 | 2 |
| moving_different_root | 1977 | 1740 |
| mixed_replication | 66 | 54 |
| stable_other_mask | 9 | 8 |
| stable_and_advancing | 9 | 5 |

## Source review order

The estimates count logical memory transfers before caching, compiler cleanup or spills. Multiply by element size to obtain bytes. Shapes and trip counts are unknown at scan time.

### orgqr_kernel

FlagGems `src/flag_gems/ops/orgqr.py:59`

Load lines 60, 61, 67. Store lines 70.

Best initial candidate. Keep the output tile across Householder reflectors. With K steps and V active tile elements, a carried tile saves 2 V max(K−1,0) element transfers. The preceding identity store offers additional forwarding. The input column and tau loads are replicated across pid(1) if two column programs participate. Check output injectivity, mask fill, zero trips, stride overflow and active readers. Test a runtime range check separately.

### _kslice_trsm_kernel_notle

FlagGems `src/flag_gems/ops/linalg_solve_triangular.py:368`

Load lines 373, 383, 394. Store lines 396.

Serial FP64 or small-N triangular solve. The B tile is read in full and one row is updated on each step. Merge selected rows into the carried tile. For b rows and c active RHS columns the avoided reads are b (b−1) c elements. Preserve the stores' rounding and synchronization. Prefetch the A row and diagonal separately. Verify two active K slices after the early return, plus bounds and stride conditions.

### _fused_add_rms_norm_backward_kernel_no_tiling

Liger `src/liger_kernel/ops/backends/_ascend/ops/fused_add_rms_norm.py:305`

Load lines 310, 315, 322, 353, 366. Store lines 359, 368.

Ascend-specific Liger variant. Carry the per-program dW vector. For C valid columns and J iterations the potential saving is 2 C max(J−1,0) element transfers per program. Must rule out aliases with the program's own input and dX streams. Distinct parameter names and race freedom alone do not do that.

### _onesided_jacobi_svd_kernel

FlagGems `src/flag_gems/runtime/backend/_ascend/ops/linalg_matrix_norm.py:47`

Load lines 48, 49. Store lines 60, 61.

Ascend-specific Jacobi iteration. Hold column p while q advances within the same A allocation. Across a sweep of K columns and M rows, the potential saving is M (K−1) (K−2) element transfers for K≥2. Prove p<q<N and valid row strides, preserve the target barrier and precision. This needs index reasoning within one argument.

### _small_jacobi_svd_kernel

FlagGems `src/flag_gems/ops/svd.py:272`

Load lines 273, 274, 296, 297. Store lines 293, 294, 300, 301.

Generic Jacobi iteration with stable p and advancing q on two workspaces. Both loops use static_range. Inspect straight-line forwarding after unrolling.

### _panel_solve_kernel

FlagGems `src/flag_gems/ops/triangular_solve.py:354`

Load lines 357, 364, 370, 373, 382. Store lines 418.

Mixed dependence. X history must be retained while A panel, left block and diagonal may be prefetched across active RHS programs. Check separate copy branches, early exits, aliasing and partial tiles. Prefetch changes latency rather than element count.

### _layernorm_bwd_dx_fused_triton

AITER `aiter/ops/triton/_triton_kernels/normalization/norm.py:709`

Load lines 712, 713, 714, 724, 729. Store lines 720, 725, 730.

AITER blocked backward. W can be replicated, whereas DW and DB advance across columns. Their per-program rows are revisited in the outer loop. A transformation across both loops needs a live-state and occupancy analysis.

### liger_cross_entropy_kernel

TritonBench `tritonbench/operators/cross_entropy/liger_cross_entropy.py:166`

Load lines 168, 191. Store lines 218.

TritonBench. In-place X advances across column blocks. Weights are possible replicated reads only with HAS_WEIGHT and multiple participating rows. Check ignored labels and the active provider. This is not a stable X update.

## Method and limits

The manifest records per-file hashes. summary.json lists roots, Git heads and package pins. The scanner looks for directly decorated Triton and Gluon JIT functions including helpers. It skips common test, generated and benchmark paths, and uses original vendor sources in preference to the local cross-pipeline extraction. Tests embedded in example modules can remain.

Functions are deduplicated across roots by their AST signature and body with decorators, name and docstring removed and Triton imports normalized. The first copy represents all matches. Per-project counts are raw. Functions with renamed parameters or locals may still be clones.

Each loop counts once per applicable tag. Tags overlap. Only direct ordinary language loads and stores in the nearest enclosing loop qualify. Nested memory lines, atomics, barriers and opaque calls are recorded for review. Descriptor calls and generated code can be missed.

same_address requires the same pointer AST and preceding lexical definitions of its names. The scanner follows assignments and augmented assignments within that loop. An induction variable or recurrence yields advancing, which does not imply distinct addresses every step. Conditional or multiple definitions, memory-derived indices and opaque expressions can be unknown. Stable means no detected loop dependence. This lexical analysis is not SSA or alias analysis. stable_matched also requires the same stable mask and a load before a store. stable_other_mask includes changing or unequal masks. possible_owner adds a program ID in the address dependencies. Program ID dependence alone does not imply injectivity.

different_roots marks a load whose estimated leftmost pointer parameter differs from every direct store root. moving_different_root requires such a load to advance. mixed also requires a load sharing a store root. mixed_promotion adds a stable matched pair. A shared root does not imply aliasing, and distinct roots do not imply disjointness. mixed_replication requires the different-root advancing load to lack at least one program axis used by a store address. replicated_read relaxes that test to any load. The scanner includes lexical dependencies of address, mask, immediate loop bound and conditions inside that loop. It can miss enclosing control flow, reassignment through aliases, early exits and specialization.

Loops in loops.json are sorted by a heuristic that favors stable matched pairs, program ID dependence and mixed streams. Manual review above weighs potential reuse and proof complexity. Before transforming, verify active-program multiplicity, actual addresses, aliases within each program, integer overflow, effects, ordering, nonempty execution, masked values and spills.
