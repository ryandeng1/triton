"""Load selected pinned upstream definitions. Direct execution fetches the source trees."""
import ast
from hashlib import sha256
import os
from pathlib import Path

import triton
import triton.language as tl

from semantic_prevalence_survey import SPECS, fetch

CACHE = Path(os.environ.get("SEMANTIC_SURVEY_CACHE", "/tmp/semantic-survey-cache"))
FLAGGEMS = next(p for p in SPECS if p["name"] == "FlagGems")
SGLANG = dict(name="SGLang", repository="sgl-project/sglang", revision="4d0ad407b968f3793dee60956e82f4d4d848781f",
              source_roots=["python/sglang/"])
TORCHAO = dict(name="TorchAO", repository="pytorch/ao", revision="3e2683f61744f8de603b58414ce5ef837eb593d9",
               source_roots=["torchao/"])


def load(project, source, *helpers, strip_registration=False, bindings=None):
    root = project.get("root", CACHE / (project["name"] + "-" + project["revision"]))
    path = root / source["path"]
    data = path.read_bytes()
    if sha256(data).hexdigest() != source["source_sha256"]:
        raise ValueError(f"unexpected upstream source at {path}")
    names = (*helpers, source["function"])
    nodes = [n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if len(nodes) != len(names):
        raise ValueError(f"cannot resolve all functions from {path}")
    if strip_registration:
        # FlagGems @libentry registration requires the whole provider.
        for node in nodes:
            node.decorator_list = node.decorator_list[-1:]
    module = ".".join(Path(source["path"]).with_suffix("").parts[1:])
    ns = {"triton": triton, "tl": tl, "__name__": module, **(bindings or {})}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return tuple(ns[name] for name in names)


if __name__ == "__main__":
    for project in (FLAGGEMS, SGLANG, TORCHAO):
        fetch(project, CACHE)
