"""把数据集清单拷进仓库：只拷文字，不拷图。

图片不进仓库（`.gitignore` 的 `/data/*`），但清单值得进：它记着每张图的来源、
类别和 train/val 归属，几十万行文字就能让别人核对「2,170 张验证集是怎么切的」
「梗图为什么占一半」「去重到底删了哪 712 张」，而不用下载 3.5 GB 第三方图片。

用法（在仓库根目录）：

    python tools\\sync_manifests.py            # 拷进 data/manifests/ 并打印统计
    python tools\\sync_manifests.py --check    # 只比对，不写文件；仓库里的过期了就以 1 退出

清单本身由 `tools/build_kind_dataset.py`（训练池）和 `tools/fetch_extra_pools.py`
（外部池子）生成，这里只做搬运和体检。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# (仓库里的名字, 生成它的工具会在哪写出来)
MANIFESTS = (
    ("kind8.jsonl", "data/datasets/kind8/manifest.jsonl"),
    ("extra.jsonl", "data/datasets/extra/manifest.jsonl"),
)

DEST_DIR = "data/manifests"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{number}: 不是合法 JSON：{error}") from error
    return rows


def describe(rows: list[dict]) -> str:
    """一行统计：总行数 + 按 split 或按 class 的分布。"""
    parts = [f"{len(rows)} 行"]
    splits = Counter(row.get("split") for row in rows if row.get("split"))
    if splits:
        parts.append(" / ".join(f"{name} {count}" for name, count in sorted(splits.items())))
    classes = Counter()
    for row in rows:
        for label in row.get("labels") or ([row["class"]] if row.get("class") else []):
            classes[label] += 1
    if classes:
        parts.append(" / ".join(f"{name} {count}" for name, count in classes.most_common()))
    return "  ·  ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把 data/datasets 下的清单拷进 data/manifests")
    parser.add_argument("--check", action="store_true", help="只比对，不写文件")
    args = parser.parse_args(argv)

    dest_dir = REPO_ROOT / DEST_DIR
    stale = 0
    missing = 0

    for name, source in MANIFESTS:
        source_path = REPO_ROOT / source
        dest_path = dest_dir / name

        if not source_path.exists():
            print(f"[跳过] {source} 不存在（先跑下载器或 build_kind_dataset.py）")
            missing += 1
            continue

        rows = read_jsonl(source_path)
        print(f"{name:<12} ← {source}")
        print(f"             {describe(rows)}")

        same = dest_path.exists() and read_jsonl(dest_path) == rows
        if args.check:
            if not same:
                print(f"             [!] 仓库里的 {DEST_DIR}/{name} 与本地不一致")
                stale += 1
            continue
        if same:
            print("             = 已是最新")
            continue

        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, dest_path)
        print(f"             写入 {DEST_DIR}/{name}（{dest_path.stat().st_size / 1024:.1f} KB）")

    if args.check:
        if stale:
            print(f"\n{stale} 份清单过期了，跑一次 tools\\sync_manifests.py 同步。")
            return 1
        if missing:
            print("\n本地缺清单，没法比对（新克隆的仓库本来就只有仓库里那份）。")
            return 0
        print("\n仓库里的清单与本地一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
