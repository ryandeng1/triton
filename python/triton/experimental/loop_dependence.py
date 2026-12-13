"""Opt-in launch for loop dependence analysis of plain @triton.jit kernels.

Set TRITON_EXPERIMENT_PIPELINE_ALL=auto.4 before starting the process.
Use ordinary, stable CUDA allocations with no other virtual mappings or
concurrent mutation. Arguments must stay valid through the kernel launch.
Re-enter launch for each new binding, including views and grid changes.
"""
import os
import re
from copy import deepcopy

import triton
from triton.compiler import ASTSource

FLAG = "TRITON_EXPERIMENT_PIPELINE_ALL"


def _facts(args, grid, signature, names, attrs):
    """Return binding facts only. Unknown bindings fall back to ordinary JIT."""
    try:
        import torch
    except ImportError:
        return None
    if any(type(x) is not int or not 0 < x < 2**31 for x in grid):
        return None
    spans = []
    device = torch.device("cuda", torch.cuda.current_device())
    for i, (arg, name) in enumerate(zip(args, names, strict=True)):
        kind = signature[name]
        if kind == "constexpr":
            continue
        if type(arg) is int and kind == "i32" and -(2**31) <= arg < 2**31:
            attrs.setdefault((i, ), []).append(("tt.experiment_scalar", arg))
        elif isinstance(arg, torch.Tensor):
            if (arg.device != device or arg.layout != torch.strided or arg.is_conj() or arg.is_neg() or arg.numel() == 0
                    or not isinstance(kind, str) or not kind.lstrip("k").startswith("*")):
                return None
            storage = arg.untyped_storage()
            start = storage.data_ptr()
            end = start + storage.nbytes()
            if not start or not start <= arg.data_ptr() < end:
                return None
            ext = min((end - arg.data_ptr()) // arg.element_size(), 2**31 - 1)
            if ext <= 0:
                return None
            tag = attrs.setdefault((i, ), [])
            tag.extend(("tt.experiment_grid_" + a, n) for a, n in zip("xyz", grid, strict=True))
            tag.append(("tt.experiment_elements", ext))
            spans.append((start, end, i))
        elif type(arg) not in (int, float, bool) or not isinstance(kind, str) or "*" in kind:
            return None
    if not spans:
        return None
    # Union intersecting *storage spans*, including views, then number the
    # components in argument order so a new address alone cannot change a key.
    component = {}
    high = group = 0
    for start, end, index in sorted(spans):
        if start >= high:
            group += 1
        high = max(high, end)
        component[index] = group
    canonical = {}
    for idx, group in sorted(component.items()):
        label = canonical.setdefault(group, len(canonical) + 1)
        attrs[(idx, )].append(("tt.experiment_region", label))
    return attrs


def launch(fn, grid, *args, num_warps=4, num_stages=3):
    """Launch with the complete positional argument list, including constexprs.

    The returned object is for diagnostics. Never reuse it for another binding.
    """
    options = dict(num_warps=num_warps, num_stages=num_stages)
    mode = os.getenv(FLAG, "")
    if not re.fullmatch(r"auto\.([1-9]|1[0-6])", mode) or not isinstance(fn, triton.runtime.JITFunction):
        return fn[grid](*args, **options)
    # Plain CUDA launches only. In particular, an explicit pointer type can
    # change the units of the storage bound inferred from tensor.element_size().
    if (fn.pre_run_hooks or fn.debug or triton.knobs.runtime.debug or triton.knobs.compilation.instrumentation_mode
            or triton.knobs.runtime.add_stages_inspection_hook
            or any(p.annotation_type.startswith("*") for p in fn.params)):
        return fn[grid](*args, **options)
    if not isinstance(grid, tuple) or not 1 <= len(grid) <= 3:
        raise ValueError("expected a fixed 1D, 2D or 3D tuple grid")
    if len(args) != len(fn.arg_names):
        raise ValueError("supply the full positional argument list, including constexprs")
    grid = grid + (1, ) * (3 - len(grid))
    device = triton.runtime.driver.active.get_current_device()
    _, _, target, backend, binder = fn.device_caches[device]
    if target.backend != "cuda":
        return fn[grid](*args, **options)
    _, signature, constants, raw = fn._pack_args(backend, {}, *binder(*args))
    attrs = _facts(args, grid, signature, fn.arg_names, deepcopy(raw))
    if attrs is None:
        return fn[grid](*args, **options)
    source = ASTSource(fn, signature, constexprs=constants, attrs=attrs)
    binary = triton.compile(source, target=target, options=options)
    if getattr(binary.metadata, FLAG, None) != mode:
        raise RuntimeError("expected the patched compiler with the selected mode in the cache key")
    # As in JITFunction.run, guard cached specializations against changed globals.
    for (name, _), (value, namespace) in fn.used_global_vals.items():
        if namespace.get(name, object()) != value:
            raise RuntimeError(f"Global variable {name} has changed since we compiled this kernel")
    binary[grid](*args)
    return binary
