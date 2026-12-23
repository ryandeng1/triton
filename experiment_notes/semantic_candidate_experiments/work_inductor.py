"""Capture Inductor's generated CUDA Triton definitions on a fresh cache.

From the Triton root, run with PYTHONPATH=python and a CUDA PyTorch install:
python experiment_notes/semantic_candidate_experiments/work_inductor.py \
    --cache /tmp/work-inductor-fresh --output /tmp/work-inductor-results

This is graph-level numerical validation. Compiled candidates are counted even
if Inductor chooses a different configuration for the actual launch.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess


def workloads(torch):
    F = torch.nn.functional

    def data(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    def ids(limit, *shape):
        return torch.randint(limit, shape, device="cuda")

    yield "normalization", "residual_layer_norm", (
        lambda x, r, w, b: F.layer_norm(x + r, (768,), w, b)
    ), (data(512, 768), data(512, 768), data(768), data(768))
    yield "classification", "vocabulary_cross_entropy", (
        lambda x, target: F.cross_entropy(x, target, label_smoothing=0.1)
    ), (data(256, 32000), ids(32000, 256))
    yield "vision", "group_norm_pool", (
        lambda x, w, b: F.avg_pool2d(F.silu(F.group_norm(x, 8, w, b)), 2)
    ), (data(8, 64, 32, 32), data(64), data(64))
    yield "attention", "causal_attention", (
        lambda q, k, v: ((q @ k.transpose(-2, -1) / 8).masked_fill(
            torch.ones(256, 256, device=q.device, dtype=torch.bool).triu(1), -float("inf")
        ).softmax(-1) @ v)
    ), (data(4, 8, 256, 64), data(4, 8, 256, 64), data(4, 8, 256, 64))
    yield "indexing", "embedding_bag_mean", (
        lambda w, idx: F.embedding(idx, w).mean(1)
    ), (data(4096, 128), ids(4096, 128, 32))
    yield "mlp", "swiglu", (
        lambda x, gate, bias: x * F.silu(gate + bias)
    ), (data(1024, 1024), data(1024, 1024), data(1024))
    yield "normalization", "rms_norm", (
        lambda x, w: F.rms_norm(x, (4096,), w, eps=1e-5)
    ), (data(512, 4096), data(4096))
    yield "vision", "bilinear_upsample", (
        lambda x: F.interpolate(x, (61, 67), mode="bilinear", align_corners=False)
    ), (data(4, 32, 32, 32),)
    yield "ranking", "cosine_embedding", (
        lambda x, y: F.cosine_similarity(x, y, dim=-1)
    ), (data(128, 64, 384), data(128, 1, 384))
    yield "scan", "discounted_rewards", (
        lambda x, w: (x * w).flip(1).cumsum(1).flip(1) / w
    ), (data(32, 4096), torch.linspace(1, 0.1, 4096, device="cuda"))
    yield "indexing", "weighted_scatter", (
        lambda x, weights, idx: torch.zeros_like(x).scatter_add(0, idx, weights * x)
    ), (data(4096, 64), data(4096, 1), ids(4096, 4096, 1).expand(4096, 64))
    yield "classification", "binary_logits_loss", (
        lambda x, targets: F.binary_cross_entropy_with_logits(x, targets)
    ), (data(2048, 512), torch.rand(2048, 512, device="cuda"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def collect(root, family, operation, phase, records):
    for ir in sorted((root / "triton").glob("*/*.ttir")):
        meta = json.loads(ir.with_suffix(".json").read_text())
        if meta["hash"] in records:
            continue
        source = Path(re.search(r'loc\("([^"]+\.py)":\d+:\d+\)', ir.read_text())[1])
        source.relative_to(root / "torch")
        records[meta["hash"]] = dict(
            operation=operation, family=family, phase=phase, name=meta["name"],
            site=f"{operation}/{source.stem}/{meta['name']}", definition=digest(source),
            ttir=digest(ir), ttgir=digest(ir.with_suffix(".ttgir")), cubin=digest(ir.with_suffix(".cubin"))
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.cache.resolve()
    root.mkdir(parents=True)
    args.output.mkdir(parents=True)
    os.environ.update(TRITON_CACHE_DIR=str(root / "triton"), TORCHINDUCTOR_CACHE_DIR=str(root / "torch"),
                      TORCHINDUCTOR_COMPILE_THREADS="1", TRITON_RENAME_SCRATCH="0")

    import torch
    import triton
    from triton._C import libtriton

    torch._inductor.config.triton.autotune_pointwise = False
    torch.manual_seed(1729)
    tol = dict(atol=5e-5, rtol=5e-4)
    records, graphs = {}, []
    report = dict(torch=torch.__version__, torch_revision=torch.version.git_version, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), triton=triton.__version__, compiler=digest(Path(libtriton.__file__)),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  driver=digest(Path(__file__)), cache=str(root), seed=1729, tolerance=tol,
                  scope="FP32 static fullgraph Inductor forward and autograd vs eager. First compile attribution. "
                        "Compiled candidates, not launch counts. No performance measurements.", graphs=graphs)

    for family, operation, fn, inputs in workloads(torch):
        trainable = [v for v in inputs if v.requires_grad]
        expected = fn(*inputs)
        dy = torch.randn_like(expected)
        expected_grad = torch.autograd.grad(expected, trainable, dy)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)
        output = compiled(*inputs)
        torch.testing.assert_close(output, expected, **tol)
        collect(root, family, operation, "forward", records)
        grads = torch.autograd.grad(output, trainable, dy)
        torch.testing.assert_close(grads, expected_grad, **tol)
        collect(root, family, operation, "backward", records)
        rows = [row for row in records.values() if row["operation"] == operation]
        graphs.append(dict(family=family, operation=operation, shapes=[list(v.shape) for v in inputs],
                           gradients=len(grads), status="passed", compiled=len(rows)))
        report.update(compiled=len(records), definitions=len({r["definition"] for r in records.values()}),
                      families=len({r["family"] for r in records.values()}))
        for name, obj in [("index", records), ("summary", report)]:
            (args.output / f"{name}.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
        print(operation, len(rows), report["definitions"], "total definitions", flush=True)


if __name__ == "__main__":
    main()
