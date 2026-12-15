# 数据集清单（文字版索引）

这两个 `.jsonl` 是训练四类画面分类器时用的**清单**：每行一张图，记着它的相对路径、
类别、来源和归属（train / val）。图片本身也在仓库里（见下一节），清单仍然单独保留，
因为「来源」和「这一轮切了谁进验证集」这两件事只有它能回答——扫目录是扫不出来的。

## 图片也在仓库里

```text
data/datasets/kind8/插画/   2,354 张   158 MB
data/datasets/kind8/梗图/   5,598 张   305 MB
data/datasets/kind8/照片/   2,270 张   268 MB
data/datasets/kind8/截图/     597 张    60 MB   → 共 10,819 张，791 MiB（829,733,697 B）
```

clone 下来就能直接训练，不用再跑下载器：

```bat
python tools\train_feature_plugin.py --data data\datasets\kind8 --loss ce --class-weight ^
  --semantic --out plugins\kind --id kind --name 画面类型 --target tag --threshold 0.5 ^
  --epochs 400 --lr 0.05 --l2 3e-3 --binary-label 插画 --priority 10
```

（`.npz` 特征缓存和 `kind8/manifest.jsonl` 没有进仓库：前者 82 MB 且能重算，后者是
本目录 `kind8.jsonl` 的副本。两者的生成方法都在 `docs\CLASSIFIER.md`。）

上游的原始池子（`data/datasets/raw`、`data/datasets/extra`、`data/datasets/kindset5`）仍然
不进仓库——`kind8` 里就是它们被硬链接进来的最终训练集，要重跑下载器才需要那 3.5 GB。

## 文件

| 文件 | 行数 | 生成者 | 内容 |
| --- | --- | --- | --- |
| `kind8.jsonl` | 10,819 | `tools\build_kind_dataset.py` | 训练池：`path` / `labels` / `source` / `split`。train 8,649 / val 2,170 |
| `extra.jsonl` | 3,696 | `tools\fetch_extra_pools.py` | 外部池子（还没拼进训练目录）：`path` / `source` / `class` / `bytes` |

`kind8.jsonl` 的类别分布：梗图 5,598 / 插画 2,354 / 照片 2,270 / 截图 597。
按来源：

```text
safebooru-meme 2882  safebooru-texted 2628  coco-hf 793   chinesebqb 715
met-meme 691         kind-photo 617        safebooru-illust 590  picsum 584
rico 460             safebooru-meme2 446   landscape 175  kind-screenshot 112
commons 101          desktop 25
```

`extra.jsonl` 按来源：`coco-hf` 800、`chinesebqb` 716、`met-meme` 700、`picsum` 700、
`rico` 472、`landscape` 180、`commons` 101、`desktop` 27。

## 字段

```json
{"path": "data/datasets/kind8/插画/safebooru-illust__illustration-00000.jpg",
 "labels": ["插画"], "source": "safebooru-illust", "split": "val"}
```

- `path` —— 相对仓库根、正斜杠。文件名是 `<来源>__<原编号>.jpg`，重名不影响（`__` 前是来源）。
- `labels` —— 本训练池里的类名（中文，和 `plugins\kind\labels.json` 一致）。`extra.jsonl` 用 `class`。
- `source` —— 哪条流水线下的，出问题按它回溯。
- `split` —— `train` / `val`，由 `build_kind_dataset.py` 按 `index % 5 == 0` 确定性划分；
  带 `+blur` 后缀的来源是模糊增强实验的副本（那次实验的结论是不做，副本没进最终数据）。

## 重建图片

```bat
python tools\fetch_illustration_dataset.py --out data\datasets\kind --illustrations 1000 --photos 600 --memes 450 --screenshots 120
python tools\fetch_illustration_dataset.py --out data\datasets\kind --top-up --pages 3 --illustrations 600 --photos 0 --memes 0 --screenshots 0
python tools\fetch_meme_dataset.py --out data\datasets\meme_vs_illustration --positives 3000 --negatives 2000 --hard-negatives 1000
python tools\fetch_extra_pools.py --which all --workers 16
python tools\build_kind_dataset.py --kind data\datasets\kind --meme data\datasets\meme_vs_illustration ^
  --extra data\datasets\extra --out data\datasets\kind8 --manifest data\datasets\kind8\manifest.jsonl
```

跑完用 `python tools\sync_manifests.py --check` 比对仓库里这份和本地新生成的：不一致会以 1 退出，
`python tools\sync_manifests.py` 则直接同步过来。行数对不上通常意味着上游真的变了
（safebooru 的图会被删、HF 数据集会换分片），这时候数字要重新量。

## 版权

清单里只有路径和标签，**没有任何图片字节**。图片来自 safebooru、COCO、RICO、中文表情包
（chinesebqb）、维基共享资源、picsum、met-meme 等各自授权不同的地方，重新分发前请自己确认
对应许可；这份清单只是记录，不是授权。`docs\CLASSIFIER.md` 里写了每一类只用它们做什么。
