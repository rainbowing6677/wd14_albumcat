# 安装与用法

> 装依赖、下模型、配置、自检和标签格式。

> 本文是 [README](../README.md) 的延伸阅读，可以直接跳读。

## 安装

### 1. 模型

```bat
python tools\download_model.py
```

下载 `SmilingWolf/wd-v1-4-vit-tagger-v2`（356 MB）到 `models\vit\`。
默认走 hf-mirror（实测比 huggingface 快），加 `--repo` 可以换别的 WD14 变体。

顺手把特征输出也加上（只想用 WD14 自带标签的话可以跳过；想做精准角色插件就必须跑）：

```bat
python tools\add_feature_output.py
```

会写出 `models\vit\model_features.onnx`（373 MB）。

### 2. Python 依赖

```bat
tools\install_deps.cmd
```

会创建 `.venv` 并从清华源装依赖。默认装 `onnxruntime-directml`
（Windows 上用 DirectML / DX12，不依赖 CUDA）。想强制 CPU 就 `tools\install_deps.cmd --cpu`。

### 3. 配置

编辑 `config.toml`：没写的键一律用默认值（默认值都在 `src/albumcat/config.py` 里），
写错键名会直接报错。手机那条路线上真正要看的是 `[publish]` 里的几个词根（`角色` / `作品` /
`分级`）和 `tree_in_subject = true`——App 把扁平标签名原样存下来，关掉它角色就只剩裸名、没法筛。

### 4. 自检

```bat
tools\albumcat.cmd doctor
```

会检查模型文件、Python 包、推理后端、插件加载，以及防火墙有没有放行手机要连的那个端口。

## 使用

手机上那条路线的用法见 [PHONE](PHONE.md)。

### 只看不动

```bat
REM 本地打标冒烟测试——不联网、不写任何东西
tools\albumcat.cmd plan samples\
```

### 在网页里浏览和搜索图库

```bat
tools\albumcat.cmd serve --host 127.0.0.1
REM 然后浏览器打开 http://127.0.0.1:8899/ui
```

1. 点「选文件夹」或把文件夹拖进来。预览直接读取本地文件，点「建立索引」后才向服务发送长边不超过 1024 像素的缩小图。
2. 点 `插画 / 梗图 / 照片 / 截图` 筛选，或切换「按类型分组」。置信度不足的图归到「未识别」，单击图片可查看四类分数和标签。
3. 「标签搜索」匹配角色名、作品名和图片标签，多个条件可用逗号或顿号隔开。「语义搜索」支持描述画面，例如「海边黄昏」，按 Chinese-CLIP 相似度排序。搜索可以和图片类型同时使用。

索引在当前浏览器页面内保留，刷新页面后需重新导入。语义搜索需要服务端加载 Chinese-CLIP 的图像和文本模型。
细节见 [图片类型分类](CLASSIFIER.md#自己看一眼网页看板)。

要一个具体数字的话，把测试图按类别放好，启动时指一下这个目录：

```bat
tools\albumcat.cmd serve --truth-dir E:\AlbumCategories\meme_chahua_samples
```

页面顶上就会出现整轮准确度和每个类别的命中率，判错的图打红叉，可以只看判错的那些。
文件夹名就是答案（`chahua`/`插画`、`meme`/`梗图`、`photo`/`照片`、`screenshoot`/`截图` 都认），
上传的 `all\` 是拍平的副本也能对上。
细节见 [让它自己算准确度](CLASSIFIER.md#让它自己算准确度)。

## 标签长什么样

标签是**层级**的，层级分隔符在 Aves 里是 `|`（它把整串当一个扁平标签名）：

| 来源 | 标签 | 说明 |
|---|---|---|
| 角色 | `角色\|Hatsune Miku` | WD14 角色标签，`hatsune_miku_(vocaloid)` 会把括号里的作品名剥出来 |
| 作品 | `作品\|Vocaloid` | 从角色标签的括号内容推导 |
| 分级 | `分级\|R18`、`分级\|敏感`、`分级\|轻微` | 来自 WD14 的 rating head |
| 通用 | `1girl`、`twintails` ... | 有数量上限，可用 denylist 过滤 |
| 插件 | 由插件自己决定 | 例如 `低质量图片` |

### 阈值与复核带

WD14 的角色标签有几千个，误报远比漏报烦人（上游 README 也建议至少用 0.5）。所以：

```
score < review_low (0.5)              → 丢弃
review_low <= score < review_high(0.7) → 标记 needs_review，默认不发布
score >= review_high                   → 发布
```

想连复核带里的一起发布，把 `publish_review_band` 设成 `true`。
想把某个角色不管多少分都打上，写一条规则就行。

---

[← 回到 README](../README.md)
