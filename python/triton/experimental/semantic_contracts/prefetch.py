"""Opt-in, launch-dependent profitability for replicated-read prefetch on CUDA."""

import copy
import math

import torch
import triton.language as tl
from triton.runtime.errors import OutOfResources

from .native import _cuda_kernel_residency, _grid_tuple, _signature, _I32_MAX


def _binding(value):
    # A flat constexpr tuple (e.g. strides) occupies no runtime parameters.
    if isinstance(value, tl.constexpr):
        items = value.value if type(value.value) is tuple else (value.value, )
        if any(type(item) not in (bool, int, float, str) for item in items):
            raise TypeError("prefetch constexprs must be scalars or flat tuples of scalars")
        if type(value.value) is tuple:
            return ("constexpr_tuple", tuple(_signature(x) for x in value.value))
        return ("constexpr", _signature(value.value))
    return _signature(value)


def _trip_count(facts, signature, args):
    if facts["trips"] >= 0:
        return facts["trips"]
    # The IR numbers entry arguments after constexpr specialization. Only
    # flat pointer/scalar signatures have this direct one-to-one mapping.
    if "upper_arg" not in facts or not all(isinstance(ty, str) for ty in signature.values()):
        return None
    runtime = [(ty, v) for ty, v in zip(signature.values(), args) if ty != "constexpr"]
    index = facts["upper_arg"]
    if not 0 <= index < len(runtime):
        return None
    ty, upper = runtime[index]
    if ty != "i32" or type(upper) is not int or not -2**31 <= upper <= _I32_MAX:
        return None
    step = facts["step"]
    return max(0, (upper + step - 1) // step)


def _decide(grid, facts, trips, resources):
    """Estimate waves for the programs executing the loop, for each compiled binary."""
    launched = math.prod(grid)
    participants = None
    if facts is not None:
        extent = grid[facts["program_axis"]]
        width = max(0, min(extent, facts["end"]) - facts["begin"])
        participants = launched // extent * width

    variants = {}
    for name, usage in resources.items():
        capacity = usage["blocks_per_sm"] * usage["sm_count"]
        variants[name] = dict(**usage, capacity=capacity, grid_waves=(launched + capacity - 1) // capacity,
                              waves=None if participants is None else (participants + capacity - 1) // capacity)
    # Prefetch shifts reads earlier. It cannot eliminate any of them. Count
    # possible lookaheads, without assuming that masks are all true or that
    # logical loads correspond to DRAM transactions.
    opportunities = None
    selected = "base"
    eligible = []
    if participants is None or trips is None:
        reason = "unknown participation or trip count"
    elif not participants or grid[facts["axis"]] < 2 or trips < 2:
        opportunities = 0
        reason = "no participating peers or no next iteration"
    else:
        opportunities = participants * (trips - 1) * facts["loads"]
        eligible = [name for name, usage in variants.items() if name != "base" and not usage["spills"]
                    and usage["waves"] <= variants["base"]["waves"]]
        # Favor more resident blocks. On ties prefer one copy of the body.
        if eligible:
            selected = max(eligible, key=lambda name: (variants[name]["capacity"], name == "shared"))
            reason = "lookahead without extra participant waves or local memory"
        else:
            reason = "no candidate without extra participant waves or local memory"
    return dict(grid=grid, launched=launched, participants=participants,
                other_programs=None if participants is None else launched - participants,
                trips=trips, lookahead_loads=opportunities, selected=selected, shortlist=["base", *eligible],
                reason=reason, variants=variants)


class DRFPrefetchPlan:
    """Reuse compiled variants and their residency queries across concrete grids."""

    def __init__(self, candidates, resources, facts, args, grid, device):
        self.candidates = candidates
        self.grid = grid
        self.device = device
        self._bindings = tuple(map(_binding, args))
        self._resources = resources
        self._facts = copy.deepcopy(facts)
        self._trips = _trip_count(facts, candidates["base"].src.signature, args) if facts else None
        self._default = _decide(grid, self._facts, self._trips, resources)

    def _choice(self, grid):
        if grid is None:
            return self._default
        grid = _grid_tuple(grid)
        return self._default if grid == self.grid else _decide(grid, self._facts, self._trips, self._resources)

    def report(self, grid=None):
        return copy.deepcopy(dict(self._choice(grid), facts=self._facts))

    def __call__(self, *args, grid=None):
        if torch.cuda.current_device() != self.device or tuple(map(_binding, args)) != self._bindings:
            raise ValueError("prefetch plan requires the original device, tensor metadata and scalar arguments")
        decision = self._choice(grid)
        return self.candidates[decision["selected"]][decision["grid"]](*args)


def compile_drf_prefetch(kernel, args, *, grid, options=None):
    """Compile once and choose the CUDA implementation for each launch grid.

    Assumes data-race freedom for ordinary global memory. The native pass
    checks legality and emits the runtime safety guards. No tensor labels,
    benchmarking or trial launches are required. Pass all arguments including
    constexprs positionally. The returned plan accepts replacement tensors
    with matching metadata. An optional grid= on a call recomputes the
    decision for that grid. Callers must provide valid launches and buffers.
    report(grid)["shortlist"] includes the baseline and every prefetch
    variant passing the resource checks. Equal wave counts alone cannot
    predict a speedup. Use this list for independent tuning when feasible.
    The plan's candidates expose compiled handles that bypass argument checks.
    """
    if not isinstance(args, tuple) or len(args) != len(kernel.arg_names):
        raise ValueError("args must provide every kernel argument positionally, including constexprs")
    grid = _grid_tuple(grid)
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    if not tensors or tensors[0].device.type != "cuda" or torch.version.hip is not None or kernel.is_gluon():
        raise ValueError("DRF prefetch selection requires a Triton kernel on NVIDIA CUDA")
    device = torch.cuda.current_device()
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compile the prefetch plan before CUDA graph capture")
    if any(t.device != torch.device("cuda", device) for t in tensors):
        raise ValueError("all tensors must be on the current CUDA device")
    if any(isinstance(args[i], torch.Tensor) for i in kernel.constexprs):
        raise TypeError("prefetch plans require runtime tensor arguments")
    for value in args:
        _binding(value)
    options = dict(options or {})
    if options.get("num_ctas", 1) != 1 or any(options.get(k) for k in ("clc", "launch_cooperative_grid", "ir_override")):
        raise ValueError("prefetch selection requires ordinary single-CTA launches without IR overrides")
    if "enable_drf_prefetch" in options or "drf_prefetch_shared_body" in options:
        raise ValueError("the prefetch selector controls the prefetch variants")

    base = kernel.warmup(*args, grid=grid, **options)
    candidates = {"base": base}
    resources = {"base": _cuda_kernel_residency(base, device)}
    facts = None
    for name in ("prefetch", "shared"):
        try:
            candidate = kernel.warmup(*args, grid=grid, **options, enable_drf_prefetch=True,
                                      drf_prefetch_shared_body=name == "shared")
            info = getattr(candidate.metadata, "drf_prefetch", None)
            if not info:
                # Both layouts use the same memory proof.
                break
            if candidate.asm["cubin"] == base.asm["cubin"] or (facts is not None and info != facts):
                continue
            resources[name] = _cuda_kernel_residency(candidate, device)
        except OutOfResources:
            continue
        facts = info
        candidates[name] = candidate
    return DRFPrefetchPlan(candidates, resources, facts, args, grid, device)
