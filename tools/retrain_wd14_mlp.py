"""Retrain the Week 6 WD14 head architecture using local feature caches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("截图", "插画", "梗图", "照片")
WD14_DIM = 768


def load_features(manifest: Path, cache_path: Path):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    with np.load(cache_path, allow_pickle=False) as cache:
        features, targets, kept = cache["X"], cache["Y"], cache["kept"]
        labels = json.loads(cache["labels"].item())
    if len(kept) != len(rows) or not np.array_equal(np.sort(kept), np.arange(len(rows))):
        raise ValueError("Manifest and cache do not contain the same rows")
    rows = [rows[i] for i in kept]
    if set(labels) != set(LABELS) or any(row["split"] not in ("train", "val") for row in rows):
        raise ValueError("Expected four labels and a fixed train/val split")
    if not np.all(targets.sum(axis=1) == 1):
        raise ValueError("Expected one label per image")
    if [labels[i] for i in targets.argmax(axis=1)] != [row["labels"][0] for row in rows]:
        raise ValueError("Cached labels do not align with the manifest")
    x = np.ascontiguousarray(features[:, :WD14_DIM], dtype=np.float32)
    if x.shape[1] != WD14_DIM or not np.isfinite(x).all():
        raise ValueError("Expected finite WD14 features")
    y = targets[:, [labels.index(label) for label in LABELS]].argmax(axis=1)
    train = np.array([row["split"] == "train" for row in rows])
    return torch.from_numpy(x), torch.from_numpy(y), train


def fit(x: torch.Tensor, y: torch.Tensor, seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    head = nn.Sequential(nn.Linear(WD14_DIM, 64), nn.ReLU(), nn.Linear(64, len(LABELS)))
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001, weight_decay=0.001)
    for _ in range(30):
        for batch in torch.randperm(len(x)).split(256):
            loss = nn.functional.cross_entropy(head(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def export(heads: list[nn.Sequential], path: Path) -> None:
    nodes = []
    parameters = []
    for i, head in enumerate(heads):
        for name, parameter in zip(("w", "b", "v", "c"), head.parameters(), strict=True):
            parameters.append(numpy_helper.from_array(parameter.detach().numpy(), f"{name}{i}"))
        nodes.extend([
            helper.make_node("Gemm", ["embedding", f"w{i}", f"b{i}"], [f"h{i}"], transB=1),
            helper.make_node("Relu", [f"h{i}"], [f"r{i}"]),
            helper.make_node("Gemm", [f"r{i}", f"v{i}", f"c{i}"], [f"logits{i}"], transB=1),
            helper.make_node("Softmax", [f"logits{i}"], [f"p{i}"], axis=1),
        ])
    nodes.append(helper.make_node("Mean", [f"p{i}" for i in range(len(heads))], ["scores"]))
    graph = helper.make_graph(
        nodes, "wd14_mlp",
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["batch", WD14_DIM])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["batch", len(LABELS)])],
        parameters,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="include local expansion images in training")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.expanded:
        base, filename = ROOT / ".tmp/pr4-eval", "combined.npz"
        manifest = "combined.jsonl"
    else:
        base, filename = ROOT / "data/datasets/kind8", "embeddings.npz"
        manifest = "manifest.jsonl"
    x, y, train = load_features(base / manifest, base / filename)
    print(f"WD14 inputs: {train.sum()} train / {(~train).sum()} val", flush=True)
    heads = [fit(x[train], y[train], seed) for seed in range(3)]
    output = Path(mkdtemp(prefix="wd14-mlp-", dir=ROOT / ".tmp"))
    val = x[~train]
    for name, members in (("single", heads[:1]), ("ensemble", heads)):
        path = output / f"{name}.onnx"
        export(members, path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        probabilities = session.run(["scores"], {"embedding": val.numpy()})[0]
        with torch.inference_mode():
            expected = torch.stack([head(val).softmax(dim=1) for head in members]).mean(dim=0)
        np.testing.assert_allclose(probabilities, expected.numpy(), rtol=1e-4, atol=1e-6)
        confident = probabilities.max(axis=1) >= 0.50
        correct = confident & (probabilities.argmax(axis=1) == y[~train].numpy())
        print(f"{name}: {correct.sum()}/{len(correct)} ({correct.mean():.2%}), ONNX verified: {path}")
    (output / "labels.json").write_text(json.dumps(LABELS, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
