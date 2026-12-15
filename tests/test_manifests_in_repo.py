"""The committed dataset manifests: `data/manifests/*.jsonl`.

The 10,819 pictures now live in the repo too (`data/datasets/kind8/<class>/*.jpg`, 791 MiB),
but the manifests stay the auditable half: the images say *what* was trained on, the
manifest says *where each picture came from* and *which side of the split it landed on*.
These tests pin what "auditable" has to mean:

* every row points at a path *inside* `data/datasets/`, never at an absolute path from
  someone's laptop (that leaks a home directory and breaks on every other machine);
* a path appears once -- no image counted in two classes, no image in both splits;
* the classes are exactly the four the shipped head knows about;
* the val split is the deterministic fifth the docs promise, not whatever a rebuild
  happened to produce.

* every row points at a path *inside* `data/datasets/`, never at an absolute path from
  someone's laptop (that leaks a home directory and breaks on every other machine);
* a path appears once -- no image counted in two classes, no image in both splits;
* the classes are exactly the four the shipped head knows about;
* the val split is the deterministic fifth the docs promise, not whatever a rebuild
  happened to produce.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "data" / "manifests"
KIND8 = MANIFESTS / "kind8.jsonl"
EXTRA = MANIFESTS / "extra.jsonl"

CLASSES = {"截图", "插画", "梗图", "照片"}


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@pytest.fixture(scope="module")
def kind8_rows() -> list[dict]:
    if not KIND8.exists():
        pytest.skip("data/manifests/kind8.jsonl 不在（跑 tools\\sync_manifests.py）")
    return read_rows(KIND8)


@pytest.fixture(scope="module")
def extra_rows() -> list[dict]:
    if not EXTRA.exists():
        pytest.skip("data/manifests/extra.jsonl 不在（跑 tools\\sync_manifests.py）")
    return read_rows(EXTRA)


class TestKind8:
    def test_it_is_the_ten_thousand_image_pool(self, kind8_rows: list[dict]) -> None:
        assert len(kind8_rows) == 10_819

    def test_every_path_stays_under_data_datasets(self, kind8_rows: list[dict]) -> None:
        for row in kind8_rows:
            path = row["path"]
            assert path.startswith("data/datasets/kind8/"), path
            assert "\\" not in path, path  # backslashes broke path de-duplication once
            assert not Path(path).is_absolute()

    def test_no_path_is_listed_twice(self, kind8_rows: list[dict]) -> None:
        counts = Counter(row["path"] for row in kind8_rows)
        repeated = [path for path, n in counts.items() if n > 1]
        assert not repeated, repeated[:3]

    def test_each_row_has_one_known_class(self, kind8_rows: list[dict]) -> None:
        for row in kind8_rows:
            assert row["labels"] and set(row["labels"]) <= CLASSES, row

    def test_split_is_the_deterministic_fifth(self, kind8_rows: list[dict]) -> None:
        splits = Counter(row["split"] for row in kind8_rows)
        assert set(splits) == {"train", "val"}
        assert splits["train"] + splits["val"] == len(kind8_rows)
        assert splits["val"] == 2_170
        assert splits["train"] == 8_649

    def test_the_class_balance_matches_the_docs(self, kind8_rows: list[dict]) -> None:
        per_class = Counter(label for row in kind8_rows for label in row["labels"])
        assert per_class == {"梗图": 5_598, "插画": 2_354, "照片": 2_270, "截图": 597}

    def test_no_blurred_copies_made_it_into_the_final_pool(self, kind8_rows: list[dict]) -> None:
        # 模糊增强实验被否掉了；那条流水线会给来源加 "+blur" 后缀。
        assert not [row for row in kind8_rows if row["source"].endswith("+blur")]

    def test_every_row_names_a_source(self, kind8_rows: list[dict]) -> None:
        for row in kind8_rows:
            assert row["source"].strip(), row


class TestExtra:
    def test_every_path_stays_under_data_datasets(self, extra_rows: list[dict]) -> None:
        for row in extra_rows:
            assert row["path"].startswith("data/datasets/extra/"), row
            assert row["path"].count("/") >= 3, row

    def test_classes_are_the_four(self, extra_rows: list[dict]) -> None:
        assert {row["class"] for row in extra_rows} <= CLASSES

    def test_the_chinese_meme_pool_is_big_enough_to_matter(self, extra_rows: list[dict]) -> None:
        # v2 的梗图只有欧美模板，二次元梗图全被判成插画；补的正是这一块。
        assert Counter(row["source"] for row in extra_rows)["chinesebqb"] > 500


class TestSyncTool:
    def test_describe_counts_rows_and_splits(self, kind8_rows: list[dict]) -> None:
        tool = load_tool("sync_manifests")
        text = tool.describe(kind8_rows)
        assert "10819" in text.replace(",", "")
        assert "val 2170" in text
        assert "梗图 5598" in text

    def test_it_reads_the_committed_copy(self) -> None:
        tool = load_tool("sync_manifests")
        assert ("kind8.jsonl", "data/datasets/kind8/manifest.jsonl") in tool.MANIFESTS
        assert tool.DEST_DIR == "data/manifests"

    def test_check_mode_reports_agreement_without_writing(self, tmp_path: Path) -> None:
        tool = load_tool("sync_manifests")
        # 只验「--check 不写文件」这条契约：指向一个不存在的来源，必然走跳过分支。
        tool.REPO_ROOT = tmp_path
        assert tool.main(["--check"]) == 0
        assert not (tmp_path / "data" / "manifests").exists()
