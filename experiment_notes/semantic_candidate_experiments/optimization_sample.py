"""Deterministically sample test parameters for the compiler decision census."""
from collections import defaultdict
from hashlib import sha256

import pytest


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if not config.getoption("--warmup-only"):
        raise pytest.UsageError("optimization_sample requires Triton's --warmup-only plugin")
    groups = defaultdict(list)
    for item in items:
        groups[item.nodeid.partition("[")[0]].append(item)
    chosen = []
    excluded = []
    for name, group in groups.items():
        # Keep a larger sample from the operator library than from unit
        # tests. Its parameterizations often skip unsupported combinations.
        limit = 900 if name.startswith("python/triton_kernels/") else 256
        group.sort(key=lambda item: sha256(item.nodeid.encode()).digest())
        chosen.extend(group[:limit])
        excluded.extend(group[limit:])
    if excluded:
        config.hook.pytest_deselected(items=excluded)
    items[:] = chosen
