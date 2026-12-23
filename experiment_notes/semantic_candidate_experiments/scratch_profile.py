"""Profile the exact warmed B200 binaries from scratch_rename_final with Nsight Compute."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results/scratch_rename_final"
CASES = ("row", "bitmatrix", "layer", "matmul")
SEEDS = (11, 22, 33)
WARMUPS = 15
PREFIX = "smsp__warps_issue_stalled_"
STATES = ("barrier", "branch_resolving", "dispatch_stall", "drain", "lg_throttle", "long_scoreboard",
          "math_pipe_throttle", "membar", "mio_throttle", "misc", "no_instruction", "not_selected",
          "selected", "short_scoreboard", "sleeping", "tex_throttle", "wait")
CORE = ["smsp__warps_active.sum", "smsp__cycles_active.sum", "smsp__issue_active.sum",
        "smsp__inst_executed.sum", PREFIX + "barrier.sum"]
DETAIL = [PREFIX + state + ".sum" for state in STATES] + [
    "smsp__warps_active.sum", "smsp__warps_eligible.sum", "smsp__cycles_active.sum",
    "smsp__issue_active.sum", "smsp__inst_executed.sum", "smsp__warps_launched.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
    "sm__icc_requests.sum", "sm__icc_requests_lookup_miss.sum", "gpu__time_duration.sum",
]
GROUPS = {"core": CORE, "detail": DETAIL, "opcode": ["sass__inst_executed_per_opcode"]}


def reference(seed):
    return json.loads((SOURCE / f"bench-{seed}.json").read_text())["results"]


def plan(group):
    for seed in SEEDS[:1] if group == "opcode" else SEEDS:
        for name, row in zip(CASES, reference(seed), strict=True):
            for pair in range({"core": 12, "detail": 6, "opcode": 1}[group]):
                for mode in (("on", "off") if pair % 2 else ("off", "on")):
                    label = f"scratch_{name}_{seed}_{pair}_{mode}"
                    yield label, name, seed, pair, mode, row


def launch(group):
    import torch
    import scratch_benchmark as b

    cases = dict(zip(CASES, (b.row_indices, b.bitmatrix, b.layer_norm, b.batched_matmul), strict=True))
    kernels = {}
    last_case = previous = None
    with torch.cuda.stream(torch.cuda.Stream()):
        for label, name, seed, _, mode, row in plan(group):
            if seed != previous:
                torch.manual_seed(seed)
            if (name, seed) != (last_case, previous):
                fn, grid, warps, calls, reset, check, *stages = cases[name]()
                if (fn.__name__, grid, warps, len(calls)) != (row["kernel"], row["grid"], row["warps"],
                                                               row["calls_per_graph"]):
                    raise ValueError(f"launch mismatch for {label}")
                last_case, previous = name, seed
            key = name, mode
            if key not in kernels:
                kernels[key] = b.compile_variant(fn, grid, warps, calls[0], int(mode == "on"), *stages)
            kernel, info = kernels[key]
            expected = row["variants"][mode]
            if any(info[k] != expected[k] for k in ("cubin", "ttir", "registers", "shared_bytes", "bar_sync")):
                raise ValueError(f"binary mismatch for {label}")
            run = kernel[grid, 1, 1]
            # Bitmatrix mutates its partial sums. Its 16 calls have distinct inputs.
            reset()
            for args in calls[:WARMUPS]:
                run(*args)
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range(label):
                run(*calls[WARMUPS])
            torch.cuda.synchronize()
            check()


def collect(output, group):
    output.mkdir(exist_ok=True, parents=True)
    flags = ["--replay-mode", "application", "--nvtx", "--nvtx-include", "regex:scratch_.*/",
             "--print-nvtx-rename", "kernel", "--clock-control", "none", "--cache-control", "none",
             "--metrics", ",".join(GROUPS[group] + ["launch__registers_per_thread"]),
             "--csv", "--page", "raw", "--print-units", "base"]
    if group == "opcode":
        flags += ["--print-metric-instances", "details"]
    path = output / (group + ".csv")
    if path.exists():
        raise FileExistsError(path)
    subprocess.run(["ncu", *flags, "--log-file", str(path), sys.executable, "-B", __file__,
                    "--launch", "--group", group], check=True)
    return flags

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", required=True, choices=GROUPS)
    p.add_argument("--output", type=Path)
    p.add_argument("--launch", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.launch:
        launch(args.group)
        return
    if not args.output:
        p.error("--output is required")
    flags = collect(args.output, args.group)
    data = dict(ncu=subprocess.check_output(["ncu", "--version"], text=True).strip(), flags=flags,
                warmups=WARMUPS, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output / (args.group + ".json")).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
