"""Train a Chinese-CLIP correction on top of a frozen WD14 classification head."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from train_feature_plugin import (
    embed_all,
    embedding_fingerprint,
    load_embeddings,
    read_jsonl_rows,
    save_embeddings,
    train_head,
)


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def export_residual(
    base: onnx.ModelProto, wd14_dim: int, weights: np.ndarray, bias: np.ndarray, path: Path
) -> None:
    """Keep the base graph and add the CLIP correction before the final softmax."""
    clip_dim = weights.shape[1]
    graph = base.graph
    base_input = graph.input[0].name
    base_scores = graph.output[0].name
    graph.input[0].CopyFrom(
        helper.make_tensor_value_info("fused_embedding", TensorProto.FLOAT, ["batch", wd14_dim + clip_dim])
    )
    graph.output[0].CopyFrom(
        helper.make_tensor_value_info("fused_scores", TensorProto.FLOAT, ["batch", len(bias)])
    )
    graph.initializer.extend([
        numpy_helper.from_array(np.array([wd14_dim, clip_dim], dtype=np.int64), "feature_widths"),
        numpy_helper.from_array(np.array(1e-12, dtype=np.float32), "probability_floor"),
        numpy_helper.from_array(weights, "clip_weights"),
        numpy_helper.from_array(bias, "clip_bias"),
    ])
    graph.node.insert(0, helper.make_node(
        "Split", ["fused_embedding", "feature_widths"], [base_input, "clip_embedding"], axis=1,
    ))
    graph.node.extend([
        helper.make_node("Max", [base_scores, "probability_floor"], ["safe_base_scores"]),
        helper.make_node("Log", ["safe_base_scores"], ["frozen_log_scores"]),
        helper.make_node("Gemm", ["clip_embedding", "clip_weights", "clip_bias"],
                         ["clip_correction"], transB=1),
        helper.make_node("Add", ["frozen_log_scores", "clip_correction"], ["fused_logits"]),
        helper.make_node("Softmax", ["fused_logits"], ["fused_scores"], axis=1),
    ])
    onnx.checker.check_model(base)
    onnx.save(base, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plugin", type=Path, required=True, help="WD14 plugin directory")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with fixed train/val splits")
    parser.add_argument("--out", type=Path, required=True, help="new plugin directory")
    parser.add_argument("--cache", type=Path, help="verified WD14 + CLIP feature cache")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--l2", type=float, default=0.003)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be empty")

    plugin = json.loads((args.base_plugin / "plugin.json").read_text(encoding="utf-8"))
    if plugin.get("semantic_dim") or not plugin.get("exclusive") or plugin.get("activation") != "softmax":
        parser.error("the base must be a WD14-only, mutually exclusive softmax plugin")
    head = args.base_plugin / plugin["model"]
    if hashlib.sha256(head.read_bytes()).hexdigest() != plugin["sha256"]:
        parser.error("the base ONNX does not match the plugin checksum")
    labels = plugin["labels"]
    wd14_dim = plugin["input_dim"]

    manifest = read_jsonl_rows(args.manifest)
    if len({row["path"] for row in manifest}) != len(manifest) or {
        row["split"] for row in manifest
    } != {"train", "val"}:
        parser.error("manifest must have unique paths and both train and val splits")
    rows = [(row["path"], row["labels"]) for row in manifest]

    fingerprint = embedding_fingerprint(rows, None, semantic=True) if args.cache else None
    cached = load_embeddings(args.cache, fingerprint) if args.cache else None
    if cached is None:
        features, targets, cache_labels, kept = embed_all(rows, None, semantic=True)
    else:
        features, targets, cache_labels, kept = cached
    if len(kept) != len(rows) or len(features) != len(rows) or set(kept) != set(range(len(rows))):
        parser.error("the feature matrix must contain every manifest image")
    if set(cache_labels) != set(labels) or not np.all(targets.sum(axis=1) == 1):
        parser.error("feature labels must match the base plugin and be mutually exclusive")
    expected = [rows[i][1][0] for i in kept]
    if [cache_labels[i] for i in targets.argmax(axis=1)] != expected:
        parser.error("feature labels are not aligned with the manifest")
    targets_in_base_order = targets[:, [cache_labels.index(label) for label in labels]]
    train = np.array([manifest[i]["split"] == "train" for i in kept])
    clip = features[:, wd14_dim:]
    if clip.shape[1] == 0 or not np.isfinite(features).all():
        parser.error("CLIP features are missing or invalid")
    if cached is None and args.cache:
        save_embeddings(args.cache, fingerprint, features, targets, cache_labels, kept)

    providers = ["CPUExecutionProvider"]
    base = ort.InferenceSession(str(head), providers=providers)
    base_probs = base.run(None, {base.get_inputs()[0].name: features[:, :wd14_dim]})[0]
    base_logits = np.log(np.maximum(base_probs, np.float32(1e-12)))
    print(f"Training a {clip.shape[1]}-dimensional CLIP correction "
          f"on {train.sum()} images, validating on {(~train).sum()}", flush=True)
    weights, bias, *_ = train_head(
        clip[train], targets_in_base_order[train], args.epochs, 0.03, args.l2, 0,
        loss="ce", base_logits=base_logits[train],
    )
    fused_probs = softmax(base_logits + clip @ weights.T + bias)
    threshold = plugin["threshold"]
    for label, probs in [("WD14 experiment", base_probs), ("WD14 experiment + Chinese-CLIP", fused_probs)]:
        val = probs[~train]
        accepted = val.max(axis=1) >= threshold
        correct = (val.argmax(axis=1) == targets_in_base_order[~train].argmax(axis=1)) & accepted
        print(f"{label}: {correct.sum()}/{len(val)} ({correct.mean():.2%}), "
              f"{(~accepted).sum()} abstentions")

    args.out.mkdir(parents=True, exist_ok=True)
    exported = args.out / "head.onnx"
    export_residual(onnx.load(head), wd14_dim, weights, bias, exported)
    fused = ort.InferenceSession(str(exported), providers=providers)
    actual = fused.run(None, {fused.get_inputs()[0].name: features[~train]})[0]
    np.testing.assert_allclose(actual, fused_probs[~train], rtol=1e-5, atol=1e-6)
    plugin.update(
        model=exported.name,
        input_dim=features.shape[1],
        semantic_dim=clip.shape[1],
        sha256=hashlib.sha256(exported.read_bytes()).hexdigest(),
    )
    (args.out / "plugin.json").write_text(
        json.dumps(plugin, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
