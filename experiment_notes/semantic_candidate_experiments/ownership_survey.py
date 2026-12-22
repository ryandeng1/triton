#!/usr/bin/env python3
"""Source-only survey of repeated access and mixed loop traffic.

Requires the adjacent TritonBench checkout and the cached pins from
semantic_prevalence_survey.py. No package code is imported from the scanned
sources. Run with Python 3.12 and use --output /tmp/ownership-survey.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import semantic_prevalence_survey as prior

HERE = Path(__file__).resolve().parent
TRITON = HERE.parents[1]
FIELDS = ("loads_and_stores", "same_address", "same_advancing", "same_unknown", "same_stable",
          "stable_matched", "possible_owner", "replicated_read", "different_roots", "mixed", "mixed_promotion",
          "moving_different_root", "mixed_replication", "stable_other_mask", "stable_and_advancing")
JITS = {"triton.jit", "triton.experimental.gluon.jit"}
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef)
CONDITIONAL = (ast.If, ast.IfExp, ast.Try, ast.Match)
PURE = prior.PURE_CALLS | {"range", "static_range", "advance", "make_block_ptr", "reshape", "view", "full_like"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ancestors(node, parents, scope):
    while (node := parents.get(node)) is not None and node is not scope:
        yield node


def op(call, aliases):
    name = prior.qname(call.func, aliases)
    if prior.is_language(name):
        return name.rsplit(".", 1)[-1]
    return None


def defs(nodes):
    """Record lexical definitions for provenance. Keep the previous value on +=."""
    result = defaultdict(list)
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name in prior.targets(target):
                    value = node.value
                    if isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, (ast.List, ast.Tuple)):
                        for lhs, rhs in zip(target.elts, value.elts):
                            if name in prior.targets(lhs):
                                value = rhs
                    result[name].append((node, value))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            for name in prior.targets(node.target):
                result[name].append((node, node.iter))
    return result


class Scope:
    def __init__(self, fn, nodes, parents, aliases):
        self.fn, self.parents, self.aliases = fn, parents, aliases
        self.params = set(prior.signature_defaults(fn))
        self.definitions = defs(nodes)

    def trace(self, expr, line):
        """Over-approximate dependencies using all preceding lexical definitions."""
        pending = [(expr, line)]
        seen, axes, origins, indirect, opaque = set(), set(), set(), set(), set()
        used = set()
        while pending:
            value, at = pending.pop()
            if value is None:
                continue
            for c in ast.walk(value):
                if isinstance(c, ast.Call):
                    kind = op(c, self.aliases)
                    if kind == "program_id":
                        axis = prior.parameter(c, "axis", 0)[0]
                        axes.add(prior.text(axis) or "?")
                    elif kind == "load":
                        indirect.add(c.lineno)
                    elif kind not in PURE and getattr(c.func, "attr", None) not in PURE:
                        opaque.add(c.lineno)
                elif isinstance(c, ast.Name) and isinstance(c.ctx, ast.Load):
                    if c.id in self.params:
                        origins.add(c.id)
                    for site, rhs in self.definitions.get(c.id, ()):
                        if site.lineno < at and (site, c.id) not in seen:
                            seen.add((site, c.id))
                            used.add(site.lineno)
                            pending.append((rhs, site.lineno))
        return dict(pid=sorted(axes), parameters=sorted(origins), definitions=sorted(used),
                    indirect=sorted(indirect), opaque=sorted(opaque))

    def root(self, expr, line):
        # Follow the left side of pointer arithmetic. Index-only arguments
        # are not pointer roots. A load or a call can obscure the actual base.
        while expr:
            if isinstance(expr, ast.Name):
                sites = [(s, v) for s, v in self.definitions.get(expr.id, ()) if s.lineno < line
                         and not isinstance(s, ast.AugAssign)]
                if not sites:
                    return expr.id if expr.id in self.params else None
                site, expr = sites[-1]
                line = site.lineno
                if isinstance(site, prior.LOOPS):
                    return None
            elif isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
                expr = expr.left
            elif isinstance(expr, ast.Subscript):
                expr = expr.value
            elif isinstance(expr, ast.Call) and getattr(expr.func, "attr", None) == "to":
                expr = expr.func.value
            elif isinstance(expr, ast.Call) and op(expr, self.aliases) in {"advance", "make_block_ptr"}:
                expr = prior.parameter(expr, "base", 0)[0]
            else:
                return None
        return None

    def version(self, expr, at):
        return (prior.dump(expr), tuple(sorted((n, s.lineno) for n in prior.names(expr)
                    for s, _ in self.definitions.get(n, ()) if s.lineno < at))) if expr is not None else None


def motion(expr, definitions, aliases, conditional):
    """Follow loop-local bindings including backedges. Varying need not mean injective."""
    pending, seen, flags = [expr], set(), set()
    while pending:
        value = pending.pop()
        if value is None:
            continue
        for c in ast.walk(value):
            if isinstance(c, ast.Call):
                kind = op(c, aliases)
                if kind == "load":
                    flags.add("indirect")
                elif kind not in PURE and getattr(c.func, "attr", None) not in PURE:
                    flags.add("opaque")
        for name in prior.names(value) - seen:
            seen.add(name)
            sites = definitions.get(name, ())
            if len(sites) > 1:
                flags.add("multiple_definitions")
            for site, rhs in sites:
                if isinstance(site, prior.LOOPS):
                    flags.add("induction")
                elif isinstance(site, ast.AugAssign) or name in prior.names(rhs):
                    flags.add("recurrence")
                if site in conditional:
                    flags.add("conditional")
                pending.append(rhs)
    if flags & {"recurrence", "induction"}:
        return "advancing", sorted(flags)
    return ("unknown" if flags else "stable"), sorted(flags)


def scan_loop(scope, loop, calls, enclosing):
    nodes = list(ast.walk(loop))
    definitions = defs(nodes)
    conditional = {n for sites in definitions.values() for n, _ in sites
                   if any(isinstance(p, CONDITIONAL) for p in ancestors(n, scope.parents, loop))}
    header = loop.test if isinstance(loop, ast.While) else loop.iter
    controls = scope.trace(header, loop.lineno)["pid"]
    loads, stores, keys = [], [], {}
    effects, opaque, barriers = [], [], []
    for c, kind in calls:
        direct = enclosing[c][0] is loop
        if kind in {"debug_barrier", "barrier"}:
            barriers.append(c.lineno)
        elif kind and kind.startswith("atomic_"):
            effects.append(c.lineno)
        elif kind is None and getattr(c.func, "attr", None) not in PURE and prior.text(c.func) not in PURE:
            opaque.append(c.lineno)
        if kind not in {"load", "store"} or not direct:
            continue
        ptr = prior.parameter(c, "pointer", 0)[0]
        if ptr is None:
            opaque.append(c.lineno)
            continue
        mask, mask_kind = prior.parameter(c, "mask", 1 if kind == "load" else 2)
        other = prior.parameter(c, "other", 2)[0] if kind == "load" else None
        state, why = motion(ptr, definitions, scope.aliases, conditional)
        mask_state = motion(mask, definitions, scope.aliases, conditional)[0]
        if mask_kind == "forwarded_kwargs":
            mask_state = "unknown"
        info = scope.trace(ptr, c.lineno)
        guards = [p for p in ancestors(c, scope.parents, loop) if isinstance(p, CONDITIONAL)]
        dependencies = set(controls) | set(info["pid"]) | set(scope.trace(mask, c.lineno)["pid"])
        for g in guards:
            if hasattr(g, "test"):
                dependencies.update(scope.trace(g.test, g.lineno)["pid"])
        site = dict(line=c.lineno, column=c.col_offset, pointer=prior.text(ptr), root=scope.root(ptr, c.lineno),
                    other=prior.text(other), other_motion=motion(other, definitions, scope.aliases, conditional)[0],
                    qualifiers={kw.arg: prior.text(kw.value) for kw in c.keywords
                                if kw.arg not in {"pointer", "mask", "other", "value"}},
                    motion=state, reasons=why, mask=prior.text(mask), mask_motion=mask_state, guard_lines=[g.lineno for g in guards],
                    access_pid=sorted(dependencies), **info)
        keys[id(site)] = (scope.version(ptr, c.lineno), scope.version(mask, c.lineno))
        (loads if kind == "load" else stores).append(site)
    if not (loads and stores):
        return None
    pairs, mixed_loads, replicated = [], [], []
    for a in loads:
        for b in stores:
            if keys[id(a)][0] == keys[id(b)][0]:
                pairs.append(dict(load=a["line"], store=b["line"], motion=a["motion"],
                                  masks_equal=keys[id(a)][1] == keys[id(b)][1],
                                  masks_stable=a["mask_motion"] == b["mask_motion"] == "stable",
                                  pid=a["pid"], root=a["root"], guarded=bool(a["guard_lines"] or b["guard_lines"])))
            missing = set(b["pid"]) - set(a["access_pid"])
            if missing:
                replicated.append(dict(load=a["line"], store=b["line"], axes=sorted(missing)))
        if a["root"] and all(b["root"] and a["root"] != b["root"] for b in stores):
            mixed_loads.append(a)
    moving = [a["line"] for a in mixed_loads if a["motion"] == "advancing"]
    stable = [p for p in pairs if p["motion"] == "stable"]
    matched = [p for p in stable if p["masks_equal"] and p["masks_stable"] and p["load"] < p["store"]]
    owners = [p for p in matched if p["pid"]]
    same_base = [a["line"] for a in loads if a["root"] and any(a["root"] == b["root"] for b in stores)]
    mixed = bool(moving and same_base)
    mixed_replication = mixed and any(p["load"] in moving for p in replicated)
    partial = any(not (p["masks_stable"] and p["masks_equal"]) for p in stable)
    advancing = any(p["motion"] == "advancing" for p in pairs)
    nested = sorted({c.lineno for c, kind in calls if enclosing[c][0] is not loop and kind in {"load", "store"}})
    # Static review order, not a speed or traffic prediction.
    score = (10 * bool(owners) + 6 * bool(matched) + 3 * bool(stable) + 2 * bool(replicated)
             + 2 * mixed + min(3, len(moving)) - 4 * bool(effects) - 2 * bool(nested)
             - 2 * bool(opaque) - 2 * any(p["guarded"] for p in stable) - bool(barriers))
    flags = (True, bool(pairs), advancing,
             any(p["motion"] == "unknown" for p in pairs), bool(stable), bool(matched), bool(owners),
             bool(replicated), bool(mixed_loads), mixed, bool(matched and mixed), bool(moving),
             mixed_replication, partial, bool(stable and advancing))
    return dict(loop=loop.lineno, header=prior.text(header), loads=loads, stores=stores, pairs=pairs,
                same_root_loads=same_base, moving_distinct_root_loads=moving, replication_candidates=replicated,
                barriers=barriers, atomics=effects, opaque_calls=opaque, nested_memory=nested,
                tags=[k for k, yes in zip(FIELDS, flags) if yes], score=score)


def scan_file(task):
    name, base, rel = task
    data = (Path(base) / rel).read_bytes()
    manifest = dict(project=name, path=rel, sha256=sha(data))
    if b"jit" not in data:
        return manifest, []
    try:
        tree = ast.parse(data)
    except SyntaxError as err:
        manifest.update(parse_error=str(err))
        return manifest, []
    aliases = prior.module_aliases(tree)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    records = []
    for fn in ast.walk(tree):
        if not isinstance(fn, SCOPES):
            continue
        if not any(prior.qname(d.func if isinstance(d, ast.Call) else d, aliases) in JITS for d in fn.decorator_list):
            continue
        nodes = list(prior.local_nodes(fn))
        scope = Scope(fn, nodes, parents, aliases)
        loops = [n for n in nodes if isinstance(n, prior.LOOPS)]
        by_loop = defaultdict(list)
        enclosing = {}
        for c in nodes:
            if not isinstance(c, ast.Call):
                continue
            enclosing[c] = prior.inherited_loops(c, parents, fn)
            kind = op(c, aliases)
            for loop in enclosing[c]:
                by_loop[loop].append((c, kind))
        matches = []
        for loop in loops:
            calls = by_loop[loop]
            if not {"load", "store"} <= {kind for c, kind in calls if enclosing[c][0] is loop}:
                continue
            item = scan_loop(scope, loop, calls, enclosing)
            if item:
                matches.append(item)
        records.append(dict(project=name, path=rel, region=prior.region_for(rel), fn=fn.name, line=fn.lineno,
                            body=prior.body_hash(fn, aliases), loop_count=len(loops), matches=matches))
    return manifest, records


def counts(records):
    return dict(jit=len(records), loops=sum(r["loop_count"] for r in records),
                **{k: sum(k in m["tags"] for r in records for m in r["matches"]) for k in FIELDS})


def review(output, summary, ranked):
    """Keep a small source-reviewed shortlist distinct from automatic flags."""
    notes = [
        ("orgqr_kernel", 59, "Best initial candidate. Keep the output tile across Householder reflectors. "
         "With K steps and V active tile elements, a carried tile saves 2 V max(K−1,0) element transfers. "
         "The preceding identity store offers additional forwarding. The input column and tau loads "
         "are replicated across pid(1) if two column programs participate. Check output injectivity, "
         "mask fill, zero trips, stride overflow and active readers. Test a runtime range check separately."),
        ("_kslice_trsm_kernel_notle", 368, "Serial FP64 or small-N triangular solve. The B tile is read "
         "in full and one row is updated on each step. Merge selected rows into the carried tile. "
         "For b rows and c active RHS columns the avoided reads are b (b−1) c elements. Preserve the "
         "stores' rounding and synchronization. Prefetch the A row and diagonal separately. Verify two "
         "active K slices after the early return, plus bounds and stride conditions."),
        ("_fused_add_rms_norm_backward_kernel_no_tiling", 305, "Ascend-specific Liger variant. Carry the "
         "per-program dW vector. For C valid columns and J iterations the potential saving is "
         "2 C max(J−1,0) element transfers per program. Must rule out aliases with the program's own "
         "input and dX streams. Distinct parameter names and race freedom alone do not do that."),
        ("_onesided_jacobi_svd_kernel", 47, "Ascend-specific Jacobi iteration. Hold column p while q "
         "advances within the same A allocation. Across a sweep of K columns and M rows, the potential "
         "saving is M (K−1) (K−2) element transfers for K≥2. Prove p<q<N and valid row strides, "
         "preserve the target barrier and precision. This needs index reasoning within one argument."),
        ("_small_jacobi_svd_kernel", 272, "Generic Jacobi iteration with stable p and advancing q on two "
         "workspaces. Both loops use static_range. Inspect straight-line forwarding after unrolling."),
        ("_panel_solve_kernel", 354, "Mixed dependence. X history must be retained while A panel, left "
         "block and diagonal may be prefetched across active RHS programs. Check separate copy branches, "
         "early exits, aliasing and partial tiles. Prefetch changes latency rather than element count."),
        ("_layernorm_bwd_dx_fused_triton", 709, "AITER blocked backward. W can be replicated, whereas "
         "DW and DB advance across columns. Their per-program rows are revisited in the outer loop. "
         "A transformation across both loops needs a live-state and occupancy analysis."),
        ("liger_cross_entropy_kernel", 166, "TritonBench. In-place X advances across column blocks. "
         "Weights are possible replicated reads only with HAS_WEIGHT and multiple participating rows. "
         "Check ignored labels and the active provider. This is not a stable X update."),
    ]
    lines = [
        "# Loop ownership and mixed traffic",
        "",
        "These are syntactic candidates. No kernels were executed. The survey supplies no proof of "
        "legality, execution frequency, missed optimization or profitable speedup.",
        "",
        "## Counts",
        "",
        "| Category | All | Deduplicated |",
        "|---|---:|---:|",
        *(f"| {field} | {count} | {summary['unique'][field]} |" for field, count in summary["raw"].items()),
        "",
        "## Source review order",
        "",
        "The estimates count logical memory transfers before caching, compiler cleanup or spills. "
        "Multiply by element size to obtain bytes. Shapes and trip counts are unknown at scan time.",
        "",
    ]
    for fn, line, why in notes:
        record = next((r for r in ranked if r["fn"] == fn and r["loop"] == line), None)
        if not record:
            continue
        reads = ", ".join(str(s["line"]) for s in record["loads"])
        writes = ", ".join(str(s["line"]) for s in record["stores"])
        lines.extend([f"### {fn}", "", f"{record['project']} `{record['path']}:{line}`",
                      "", f"Load lines {reads}. Store lines {writes}.", "", why, ""])
    lines.extend([
        "## Method and limits",
        "",
        "The manifest records per-file hashes. summary.json lists roots, Git heads and package pins. "
        "The scanner looks for directly decorated Triton and Gluon JIT functions including helpers. "
        "It skips common test, generated and benchmark paths, and uses original vendor sources in "
        "preference to the local cross-pipeline extraction. Tests embedded in example modules can remain.",
        "",
        "Functions are deduplicated across roots by their AST signature and body with decorators, name "
        "and docstring removed and Triton imports normalized. The first copy represents all matches. "
        "Per-project counts are raw. Functions with renamed parameters or locals may still be clones.",
        "",
        "Each loop counts once per applicable tag. Tags overlap. Only direct ordinary language loads "
        "and stores in the nearest enclosing loop qualify. Nested memory lines, atomics, barriers and "
        "opaque calls are recorded for review. Descriptor calls and generated code can be missed.",
        "",
        "same_address requires the same pointer AST and preceding lexical definitions of its names. "
        "The scanner follows assignments and augmented assignments within that loop. An induction "
        "variable or recurrence yields advancing, which does not imply distinct addresses every step. "
        "Conditional or multiple definitions, memory-derived indices and opaque expressions can be "
        "unknown. Stable means no detected loop dependence. This lexical analysis is not SSA or alias "
        "analysis. stable_matched also requires the same stable mask and a load before a store. "
        "stable_other_mask includes changing or unequal masks. possible_owner adds a program ID in "
        "the address dependencies. Program ID dependence alone does not imply injectivity.",
        "",
        "different_roots marks a load whose estimated leftmost pointer parameter differs from every "
        "direct store root. moving_different_root requires such a load to advance. mixed also requires "
        "a load sharing a store root. mixed_promotion adds a stable matched pair. A shared root does "
        "not imply aliasing, and distinct roots do not imply disjointness. mixed_replication requires "
        "the different-root advancing load to lack at least one program axis used by a store address. "
        "replicated_read relaxes that test to any load. The scanner includes lexical dependencies of "
        "address, mask, immediate loop bound and conditions inside that loop. It can miss enclosing "
        "control flow, reassignment through aliases, early exits and specialization.",
        "",
        "Loops in loops.json are sorted by a heuristic that favors stable matched pairs, program ID "
        "dependence and mixed streams. Manual review above weighs potential reuse and proof complexity. "
        "Before transforming, verify active-program multiplicity, actual addresses, aliases within each "
        "program, integer overflow, effects, ordering, nonempty execution, masked values and spills.",
    ])
    (output / "README.md").write_text("\n".join(lines) + "\n")


def self_check():
    import textwrap
    sources = {"p += 1": "advancing", "p = p + 1": "advancing", "p = base + i": "advancing",
               "p = base + pid": "stable", "p = base + tl.load(ix)": "unknown"}
    for stmt, expected in sources.items():
        loop = ast.parse(textwrap.dedent(f"""\
            for i in range(n):
                {stmt}
                x = tl.load(p)
        """)).body[0]
        state, _ = motion(loop.body[1].value.args[0], defs(ast.walk(loop)), {"tl": "triton.language"}, set())
        assert state == expected, (stmt, state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("/tmp/ownership-survey"))
    p.add_argument("--cache", type=Path, default=Path("/tmp/semantic-survey-cache"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    self_check()
    args.output.mkdir(parents=True, exist_ok=True)
    specs = [("TritonBench", TRITON.parent / "tritonbench", ["tritonbench"]),
             ("Triton", TRITON, ["python/examples", "python/tutorials", "python/triton_kernels/triton_kernels",
                                "python/triton"])]
    for spec in prior.SPECS:
        root = args.cache / (spec["name"] + "-" + spec["revision"])
        if not (root / "READY").exists():
            p.error(f"Missing {root}. Populate the pinned package cache with semantic_prevalence_survey.fetch first.")
        specs.append((spec["name"], root, spec["source_roots"]))
    specs.append(("Vendored", HERE / "vendor", ["."]))
    tasks = []
    for name, base, roots in specs:
        for sub in roots:
            assert (base / sub).is_dir(), (base, sub)
            for path in sorted((base / sub).rglob("*.py")):
                rel = path.relative_to(base)
                if set(rel.parts) & {"test", "tests", "test_op", "benchmarks", "generated"}:
                    continue
                if path.name.startswith(("test_", "bench_")) or path.name.endswith("_test.py"):
                    continue
                if name == "Vendored" and path.name in {"kernels.py", "upsample_test.upstream.py",
                                                        "upsample_benchmark.upstream.py"}:
                    continue
                tasks.append((name, str(base), str(rel)))
    with ProcessPoolExecutor(args.workers) as pool:
        files, groups = zip(*pool.map(scan_file, tasks, chunksize=16))
    records = [r for g in groups for r in g]
    unique = {}
    for r in records:
        unique.setdefault(r["body"], r)
    kept = list(unique.values())
    ranked = sorted(({**{k: v for k, v in r.items() if k != "matches"}, **m}
                     for r in kept for m in r["matches"]), key=lambda m: -m["score"])
    for name, data in (("manifest", files), ("functions", records), ("loops", ranked)):
        prior.write_json(args.output / f"{name}.json", data)
    for key in ("same_stable", "mixed", "replicated_read", "mixed_replication"):
        prior.write_json(args.output / f"{key}.json", [r for r in ranked if key in r["tags"]])
    summary = dict(scanner_sha256=sha(Path(__file__).read_bytes()), helper_sha256=sha(Path(prior.__file__).read_bytes()),
                   pins=prior.SPECS, roots={n: [str(b), sub] for n, b, sub in specs},
                   heads={n: subprocess.check_output(["git", "-C", b, "rev-parse", "HEAD"], text=True).strip()
                          for n, b, _ in specs[:2]},
                   files=len(files), errors=[f for f in files if "parse_error" in f], raw=counts(records),
                   unique=counts(kept), by_project={n: counts([r for r in records if r["project"] == n]) for n, _, _ in specs})
    prior.write_json(args.output / "summary.json", summary)
    review(args.output, summary, ranked)
    print(json.dumps(summary["unique"], indent=2))
    for r in ranked[:15]:
        print(r["project"], r["path"], r["fn"], r["loop"], r["score"])


if __name__ == "__main__":
    main()
