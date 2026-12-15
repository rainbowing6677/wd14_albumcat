"""Check balanced-expansion manifests and, optionally, their local image bytes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

LABELS = {"截图", "插画", "梗图", "照片"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("--verify-images", action="store_true")
    args = parser.parse_args()
    root = args.project.resolve()
    asset_root = (root / "data/datasets/wd14_balanced_v1").resolve()
    all_hashes = set()
    all_paths = set()
    for role in ("train", "test"):
        manifest = root / f"data/manifests/wd14_balanced_v1_{role}.jsonl"
        rows = [json.loads(line) for line in manifest.read_text("utf-8").splitlines()]
        count = Counter()
        for row in rows:
            label, = row["labels"]
            if label not in LABELS or row["split"] != role:
                raise ValueError(f"Invalid label or role: {row['path']}")
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(asset_root / role / label):
                raise ValueError(f"Invalid data path: {row['path']}")
            sha = row["sha256"]
            if len(sha) != 64 or int(sha, 16) < 0 or path in all_paths or sha in all_hashes:
                raise ValueError(f"Duplicate path, duplicate content or invalid hash: {row['path']}")
            all_paths.add(path)
            all_hashes.add(sha)
            if args.verify_images:
                with path.open("rb") as image:
                    if hashlib.file_digest(image, "sha256").hexdigest() != sha:
                        raise ValueError(f"File fingerprint mismatch: {row['path']}")
            count[label] += 1
        if role == "train" and dict(count) != {label: 500 for label in LABELS}:
            raise ValueError(f"Expected 500 training images per class, got {dict(count)}")
        if role == "test" and set(count) != LABELS:
            raise ValueError(f"Test set lacks classes: {LABELS - set(count)}")
        print(role, dict(count))


if __name__ == "__main__":
    main()
