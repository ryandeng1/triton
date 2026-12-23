# Forwarding private global tiles in TTIR

The [pass](../../../../lib/Dialect/Triton/Transforms/ForwardPrivateTiles.cpp)
replaces a reload with the value written by the same program. It runs at the
end of the CUDA JIT's TTIR pipeline, before layout selection. It is off by
default. Use it only with defined addressing and data-race-free access to
ordinary flat global memory without virtual aliases. The pipeline requires
one CTA per program and skips CLC launches.

```python
grid = (batch,)
kernel[grid](*args, enable_drf_forwarding=True)

# Optional specialization for two densely written rows of different widths.
kernel[grid](*args, enable_drf_forwarding=True, drf_forwarding_grid_x=batch)
```

Zero or omitted grid width leaves the launch unspecialized. The CUDA launcher
checks every nonzero specialization against the actual x dimension, including
when reusing compiled kernels. Callers bypassing this launcher must enforce
that condition themselves. For saved TTIR, use
`triton-opt --triton-forward-private-tiles input.ttir`. For the full SVD
example use `--triton-forward-private-tiles="grid-x=4096"`. The pass options
`intervals=false` and `erase-stores=false` independently disable the
common-base interval test and removal of overwritten stores.

## What the pass proves

Race freedom rules out unordered conflicting accesses by other programs.
The current program can still overwrite its own inputs. The pass checks
which local store supplies each load, including active lanes, stored type
and masked-off fill. It declines volatile, atomic and unknown effects.
It can use existing argument alias groups. Neither benchmark supplies any.

* **Jacobi singular values.** Adjacent 23-element columns use padded
  32-element vectors. Their active intervals are disjoint even in one
  allocation. An intervening store to the next column leaves the first
  column available. An exact overwrite can remove an earlier store only
  when no surviving observer has seen it.
* **Thin SVD.** Each program writes complete rows of two workspaces.
  With at least three programs along x, dense rows of unequal byte widths
  cannot overlap without different programs writing a common byte. The
  compiler checks coverage and index bounds. Two programs can align their
  one shared row boundary and legally overlap, so that case keeps its loads.
* **Persistent GRU.** An initialized vector becomes an `scf.for` argument.
  The output store between reading the state and completely overwriting it
  may alias the state. A possible clobber across the loop backedge blocks
  the rewrite. Both stores in the loop and both barrier sites remain.
  Carrying the stored FP16 value preserves rounding at every timestep.

## Results from the integrated JIT

One NVIDIA B200, PyTorch 2.14.1+cu130, Triton 3.9.0 based on `5515ccd80`,
TritonBench based on `1456ea5`. Both operators use JIT bodies from FlagGems
`3f1f896fd90f5db42d167d64fcb9691326071bc2`. Each provider gets the same
inputs and launch configuration with its own preallocated buffers.

| Kernel | Cases | Example TTIR load / store counts before → after | Kernel speedup |
|---|---:|---|---:|
| Jacobi values | 3 | 23 × 3 matrix, 54 / 54 → 3 / 8 | 1.11–1.22× |
| Thin SVD | 3 | 23 × 3 matrix, 107 / 111 → 8 / 19 | 1.47–1.81× |
| Persistent GRU | 4 | Hidden width 24, 12 / 4 → 10 / 4 | 1.12–1.63× |

The [TritonBench tables](latency.txt) give milliseconds and baseline time
divided by forwarding time from one CUDA graph run per operator. All ten
cases passed bitwise comparisons and independent numerical checks. The
operator tests also compare scratch contents. The 4 × 64 Jacobi case uses
the original one-warp setting. In an earlier experiment the four-warp
baseline gave inconsistent results on repeated inputs. The cause is open.
These measurements exclude dispatch, allocations and GRU input projection.

**Coverage is narrow.** The [census replay](screen.json) changed no TTIR
in 60 previously archived TritonBench inputs or 1,122 triton_kernels inputs.
Those 79 source sites predate these operators. The replay supplied no
grid width or argument contracts and measured only IR changes.

## Reproduction

With this Triton build installed, run from the TritonBench checkout.

```bash
python -m unittest test.test_gpu.test_jacobi_svd test.test_gpu.test_persistent_gru
for op in jacobi_svd persistent_gru; do
    OMP_NUM_THREADS=1 python run.py --op "$op" --device cuda --cudagraph \
        --metrics latency,speedup,accuracy --warmup 25 --rep 100
done
```

From the Triton checkout, the coverage script requires the original
[compiler census](../optimization_census_final/README.md) cache roots.
It checks each TTIR hash before comparing the optimizer's output.

```bash
experiments=experiment_notes/semantic_candidate_experiments
python "$experiments/forward_private_tiles_screen.py" \
    --opt build/cmake.*/bin/triton-opt --cache "$OPERATOR_CACHE" "$TEST_CACHE" "$SWEEP_CACHE" \
    --output /tmp/forwarding-screen.json
```

The [CTC inference experiment](../../ctc_forwarding_experiment.py) and
[controls](../../ctc_forwarding_controls.py) separately test manual source
rewrites with the pass disabled. The shifted reads require gathers and the
two scratch rows alternate by timestep. The native pass does not infer these
changes. Run either script with `--check` for validation or `--output FILE`
for timing.
