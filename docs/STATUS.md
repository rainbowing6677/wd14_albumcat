# 当前状态与已知限制

> 哪些做法已经真机验过、哪些只有代码或模拟器证据、哪些坑还没填。

> 本文是 [README](../README.md) 的延伸阅读，可以直接跳读。

## 当前状态

| 部分 | 状态 |
|---|---|
| **Aves fork：标签只进相册 App 自己的库** | ✅ **端到端跑通**（`tools\verify_aves_tags.py` **12/12**：4/4 探针文件的 SHA256 与 mtime 都不变、数据库 `user_version=18`、appTags 逐文件对得上——每个文件恰好一个 `角色\|X` 标签、`appVectors` 表存在。提速版重装、合并语义搜索后重装各跑过一遍，都是全绿） |
| Aves fork：在相册 UI 里按角色浏览 | ✅ 已在模拟器上验过（Tags 页出现 `角色\|Hakurei Reimu 4`、`角色\|Shameimaru Aya 3`、`角色\|Kasane Teto 3`、`角色\|Kagiyama Hina 2` 等磁贴，点进去集合里只剩这个角色的照片；截图在 `docs\evidence\`） |
| Aves fork：纯 App 标签绝不会写进照片 | ✅ 代码闸门 + 调用点改造（`metadata_edition.dart` 的 `editTags()` 把只存在于 appTags 的标签从待写入集合里剔掉，所有回写 UI 改读 `fileTags`；显示/筛选仍读并集），`dart analyze` 干净 |
| Aves fork：构建（通用包） | ✅ 通过（`tools\aves_build.ps1 -Platform 'android-arm,android-arm64,android-x64'`，源码就是仓库里的 `aves/`；**374,492,781 B**，已逐 ABI 解包确认 `lib/arm64-v8a`、`lib/armeabi-v7a`、`lib/x86_64` 三个目录里都有 `libflutter.so`。比合并语义搜索前大约 75 MB，是因为 `com.microsoft.onnxruntime:onnxruntime-android` 把 `libonnxruntime.so` 打进了三个 ABI；三套 Flutter 引擎又占约 110 MB） |
| Aves fork：真机安装 | ⏳ 只在本机 x86_64 模拟器上装过；arm64 真机还没验 |
| 发布 | ✅ [Releases v0.6.1](https://github.com/Shuul0707/wd14_albumcat/releases/tag/v0.6.1) 里一个 **通用 APK**（374,492,781 B，含三套 ABI 的 Flutter 引擎，debug 签名，版本 `1.15.6+181`；含语义搜索并入原生搜索框、数据线回退、照片信息页的「图上文字」、打标签时上报原图宽高）。⚠️ v0.3.0 / v0.4.0 的包是 `-Platform android-x64` 构建的，`lib/arm64-v8a/` 里只有插件库、**没有 `libflutter.so`**，arm64 真机装上一打开就崩（用户实测）；v0.5.0 的包反过来只有 arm64 里带引擎，模拟器与 32 位机装上会崩。v0.4.1 / v0.5.1 三种 ABI 都带引擎。干净安装后跑一轮：**12 张全部打上标签、0 失败**，`tools\verify_aves_tags.py` 12/12 |
| 工程化：许可 / 安装 / CI / 单测 | ✅ 已补（MIT [LICENSE](../LICENSE)、`pip install -e ".[dml,dev]"` 与 `albumcat` 命令、**164 条 pytest** 覆盖规则 / 标签字段 / 配置 / 语义向量 / 插件 / 训练器 / 网页看板 / 尺寸先验、GitHub Actions 每次 push 跑 pytest + 仓库卫生；Flutter 侧分析手动触发。`tools/check_all.py` 是 **7 项**一条命令：仓库卫生、单测、插件链路、防火墙预检、环境自检、语义搜索契约、`/plan_batch` 契约） |
| Aves fork：没有局域网时走数据线 | ✅ 已验（`tools\phone_link.cmd` = `adb reverse tcp:8899 tcp:8899`；App 侧 `resolveReachable()` 先探填的地址再退回 `http://127.0.0.1:8899`。模拟器上把发往电脑 `10.0.2.2:8899` 的出站流量 `REJECT` 掉后，25 张仍 19 写 / 0 失败，日志写「电脑端在数据线上」；删规则后又变回局域网、3.1 s。真 USB 电缆本身没验，adb 在模拟器上走 loopback） |
| Aves fork：打标提速（自解码 448px + q88 + 批内并发） | ✅ 已量（24 张：端到端 **2.83 s**，**95 ms/张**，每张传输 43 KB。精度用同一批 24 张 A/B 量过：448/q88 vs 512 DIP/q100 是 **16/17 标签逐字相同**（唯一差异是一张界面截图里的临界角色），自解码 vs 系统取图是 **17/17 逐字相同**） |
| Aves fork：打标中途断了，已保存的标签不丢 | ✅ 已验（一批一落盘 + 单批重试一次 + 连着 3 批失败才停。A/B：`tools\slow_proxy.py` 在第 1 批之后返回 503，电脑端同样回完 8 张 → 改前 `appTags` 新增 **0** 行、改后新增 **6** 行，且都以「完成：」收尾。另有两处防御性收口：`media_store_source.dart` 只在过期条目不超过库容 **1/4** 时才清 `appTags`，`MediaStoreImageProvider.kt` 把查询失败当「未知」而不是「空」——这两处**没有**造出真故障复现） |
| 混合检索（标签 + 向量 + 角色优先） | ✅ **端到端验过，且已并进原生搜索框**（Aves 的搜索框直接吃自然语言，回车进网格；不再有单独的语义搜索页/对话框。输入带 `tag:` `#` `@` `rating>` 等 Aves 查询语法时照旧走原生筛选，电脑端连不上就提示一句并回落原生筛选）。`src/albumcat/tagdict.py` 把「黑暗的初音未来」切成 `hatsune_miku`(角色) + `dark`，`POST /query` 在真服务上回 512 维归一化向量（`tools\check_semantic.py` 现在 **42 项**，含 17 项 `/query`）；`tests\test_tagdict.py` 9 条钉住切词规则；`aves/lib/services/hybrid_ranking.dart` 的融合打分与文案有 **11 条 Dart 单测**（`flutter test` 全绿）。设备上（模拟器，12 张探针图带向量）实测：搜「黑暗的博丽灵梦」→ 4 张 Reimu 排在 `0.56/0.55/0.55/0.55`，最暗的非角色图 `0.25`，视口里从第 1 张往后滑的顺序是 **4 张 Reimu → 3 张 Aya → 2 张 Hina → 3 张 Teto**（与网格一致）；搜「黑暗的初音未来」相册里没有初音 → 退回均衡权重 `0.50/0.32/0.14` 并明说「相册里没有这些角色的标签」。结果页横幅写的就是这句话。中文对照表 `src/albumcat/data/tag_zh.json`：9083 个标签、95.9% 有中文名、343 个系列 |
| 语义搜索（Chinese-CLIP） | ✅ **已导出模型、已建向量、已端到端验排序**。代码在 `src/albumcat/semantic.py`、`/semantic` `/encode_text` `/query` `/semantic/model` 四个端点、Aves 侧 `appVectors` 表（schema **v18**）与端侧文本塔；`models/chinese-clip/` 下 `image_encoder.onnx` 344.9 MB、`text_encoder.onnx` 408.4 MB（单文件内嵌权重）、`vocab.txt` 21,128 行，由 `tools\export_chinese_clip_onnx.py` 从 `OFA-Sys/chinese-clip-vit-base-patch16` 导出（700 MB 不进仓库）。设备侧已验：v17→v18 升级保住 12 行旧标签；重跑打标写入 12 行 512 维 float32 向量；向量建好后搜索框自动「按意思搜」（建议行给出「按意思搜「黑暗的初音未来」」，回车进结果页），结果页顶上的横幅写出听懂了什么。18 条 pytest 覆盖向量打包 / 余弦 / WordPiece 分词 / 缺模型降级，42 项契约分别钉住「有模型」与「没模型」两条路径 |
| 图上文字（OCR） | ✅ **端到端验过**（模拟器，25 张一轮）：`appOcr` 表 schema **19**，空文字也写行（下次不再重扫）。收尾统计「19 张写了标签，6 张没认出来，0 张失败，**25 张认出了文字**」；搜索框输入「上海站」→ 建议行「搜图片上的文字「上海站」」→ 点进去 **1/1 `albumcat-ocr`**；打开它 → 菜单 **Info** → 基本信息下方出现「初音未来 演唱会 2026 / 上海站·3月21日」+ 落款 `rapidocr · 2 行 · 时间`。服务端首次 2.31 s、同图走 memo 1.09 s；`pytest` **128 条**、`GET /ocr` 报 `available: true` |
| OCR 是打标页上的**开关**（v0.6.0） | ✅ 实测：同一批图上 OCR 约 **890 ms/张**，而 WD14 + 特征 + 插件头 + CLIP 合计只有 **149 ms** —— 认字占了整轮 85%。于是手机端「顺便认出图上的文字」勾选框（`settings.aiTaggingReadText`，**默认不勾**）决定是否发 `include_ocr`；不勾时缩略图也按 448px 取（更小更快）。读过的图有 `appOcr` 行（哪怕空）就不再重读，随时可以再打开补读。服务端 `[ocr] enabled` 仍是总闸 |
| 核心引擎（推理/规则/插件/发布/撤销） | ✅ 代码完成 |
| 模型下载、依赖安装、DirectML 后端 | ✅ 就绪 |
| 首次真实推理（预处理契约验证） | ✅ 通过（纯色/渐变图给出 `Monochrome`/`no Humans` 等应有标签） |
| 768 维特征输出 + `feature` 插件链路 | ✅ 通过（`tools\check_feature_plugin.py` 自检，分数与独立计算吻合到 1e-7） |
| `feature` 插件的**训练**闭环（由修正样本训头） | ✅ 通过（`albumcat train`，合成数据与真实图像上都验过端到端） |
| 图片类型分类（插画／梗图／照片／截图） | ✅ **v5 已重训、已替换、已验标签落地，并能在网页上看分数**（`GET /ui` + `POST /classify`，`src/albumcat/webui.py`，8 条 pytest 钉住「不连 CDN／路由对齐／带令牌头／truth 对齐」）。头吃 **WD14 768 维 + Chinese-CLIP 512 维 = 1,280 维**（`plugins/kind/head.onnx`，**20,684 B**），互斥只发冠军、冠军低于 0.5 就弃权；CLIP 塔由 `serve` 复用（语义搜索那个），拿不到就弃权而不是猜。手机端 Tags 页直接多出「插画」「梗图」磁贴（**不需要改 App、不需要发版**，现有 v0.6.x 就认）。训练数据 10,819 张（插画 2,354／梗图 5,598／照片 2,270／截图 597：safebooru 两个下载器 + 中文表情包 chinesebqb + COCO + RICO 截图 + 维基/landscape/picsum，`tools\build_kind_dataset.py` 跨类去重并按 index 切 train/val），验证集 2,170 张 **exact-match 87.6%**（纯 WD14 的上一版 87.1%，但 `插画` 召回 0.747 → 0.890）；手上那 135 张 held-out **83.0% → 85.9%**（插画 96.9%、梗图 88.9%）；老验证集（kindset5 随机 20% 切片 1,266 张，与 kind8 有重叠，只算回归检查）81.7% → 84.9%、叠先验 88.5%；ScreenSpot 真实 UI 截图 150 张 **148/150 = 98.7%**（从没训过，说明截图类不必再补数据）。域外：真人 cosplay 照片 11/12、手办照片 7/10 进 `照片`；白底手办图、动画截图、AI 画仍偏 `梗图`（是漏，不是混进插画）。试过「只用标签分数」「768 维 + 41 个标签分数」「只用 CLIP」「模糊增强」「另训二分类头」都更差（模糊增强 clean/mild/强模糊全掉；二分类头域外把 30% 照片叫成梗图，已删）。细节见 [图片类型分类](CLASSIFIER.md)。**分辨率先验**（`size_prior`）仍在：长边 ≤ 640 px 给「梗图」加 0.8 个 logit、≥ 2400 px 减 0.4，客户端把原图宽高随缩略图一起报（v0.6.1 起），验证集 87.7% → 88.6%。⚠️ 手机端「只标角色」勾着时普通标签不保存，要拿到类型标签得取消勾选；已经在手机上打过旧标签的，取消「跳过已经有标签的图片」重跑一遍即整行覆盖 |
| 稳定性：`serve` 不再被 DirectML 拖死 | ✅ 定位并修掉 `0xC0000005`：Chinese-CLIP 的两塔分不到 DirectML，那次失败的回退会把进程里的 DML 提供程序留在半初始化状态，之后同进程里任何一个 DirectML 会话（插件分类头）一跑就访问冲突、`serve` 直接消失——手机端看到的就是「测试连接偶尔通、一打标就失败，然后连测试也失败」。`SemanticEncoder._providers()` 现在不给 CLIP 提供 DML（CPU 约 60 ms/张），WD14 与插件头继续 DirectML；进程内 18 次请求 + HTTP 40 次请求（含向量与 OCR）不再崩，`pytest` 多一条钉住「CLIP 永远拿不到 DmlExecutionProvider」。排错步骤见 [手机端](PHONE.md) |
| 真实动漫图上的角色识别效果 | ✅ 通过（4 张样图 4/4 与人工判定一致，含一次正确的"复核带"降级） |
| HEIC 支持 | ❌ 未做（见"已知限制"） |

## 已知限制

- **fork 的标签只属于 Aves**。标签在 Aves 自己的数据库（`appTags` 表）里，
  所以电脑上的 Lightroom、手机上的别的相册 App 都看不到；卸载 Aves 或清它的数据，标签就一起没了，
  换手机也不会跟着走。
- **fork 基于上游 Aves 1.15.5**，改动落在 **11 个新文件 + 三十来个已有文件**上（逐条清单见
  [aves/FORK.md](../aves/FORK.md)「相对上游改了什么」：数据模型与两张新表、5 个回写调用点、
  设置与服务、打标页与搜索框里的语义排序（`collection_search_delegate.dart` + `semantic_search_banner.dart`），
  以及 Kotlin 侧为「质量换体积」「自己解图」「端侧文本塔」新开的
  `jpegQuality` / `getByDecoding()` / `TextEncoderHandler`——`BitmapUtils.kt` + `DebugHandler.kt` +
  `ThumbnailFetcher.kt`；另有构建配置若干，`pubspec.lock` 占了大头）；
  上游更新后要 rebase。验证只做到「模拟器 + Aves 1.15.5 libre」，换设备换版本要重量一遍。
- **抗中断只覆盖了「电脑端消失 / 连接断」这一类**。`media_store_source.dart` 里「大批量判定为过期」
  的护栏（超过库容 **1/4** 就不清 `appTags`）与 `MediaStoreImageProvider.kt` 把「查询失败」当
  「未知」而不是「空」，都是**防御性**修法，没能在设备上造出对应故障来复现
  （权限一撤安卓就直接杀进程、重进只弹授权框，进不到扫描；新推的文件又写不进模拟器的 MediaStore）。
  它们的验证只到「编译通过 + 代码路径读通」。副作用是双向的：真有大批照片被删（超过 1/4）时，
  `appTags` 里会留下几行孤儿标签——最多几行字节，比丢掉一整轮标签便宜。
- **只处理 JPEG 和 PNG，不处理 HEIC**。这两种是刻意选的：安卓**截屏就是 PNG**，
  而截屏恰恰是最值得按角色分类的那批图；JPEG 是相机默认。
  `.heic` / `.webp` 会被跳过并在报告里记一条错误，而不是让你看到一个说不出所以然的「找到 12 张」。
- **语义搜索要另导两个模型，而且图像塔只在电脑上跑**。WD14 认的是它那 9083 个标签，答不了
  「沙滩」这种自由描述；那部分靠 Chinese-CLIP 的两个塔，权重不在仓库里（int8 后约 90 MB），
  没导出前 `/semantic` 报 `available: false`，打标照旧。手机上没把文本塔下到本机（约 30 MB）时，
  查询要回落到电脑端 `/encode_text`——也就是**电脑得开着**。手机侧只存向量（float16 约 1 KB/张），
  住在 Aves 的 `app_vectors` 表里，跟标签一样不碰照片文件。
- **两套结果互补，不是替代**。Chinese-CLIP 是通用图文模型，对「某个角色叫什么」这种专有名词
  并不比 WD14 强；它强在「雨天的街道」「有人在做饭」这类没有对应 tag 的描述
  （见 [SEMANTIC](SEMANTIC.md) 第 1 节的对比）。
- **Aves 的字段选择和索引行为都已验过，但只在模拟器上验过**。字段是读源码定的：照片文件自带的标签
  它只从 `dc:subject` 读（`publish.tree_in_subject` 让层级路径也进手机端存的那份扁平列表）。
  索引行为是在安卓 15
  模拟器装 Aves 后拉它的 `metadata.db` 确认的（见 [PHONE](PHONE.md) 的「Aves 那一端，在设备上也是验过的」）。
  换成你自己的手机、自己的 Aves 版本时，值得第一件事就做这个：把 `tools\make_aves_probe.py`
  生成的 4 张探针图拷进手机、等它扫完、在「AI 打标签」里跑一轮，再拉 `metadata.db` 看
  `appTags` 里是不是每个文件恰好一行 `角色|X`（`tools\verify_aves_tags.py` 就是这段的自动版）。
  **换设备换版本，验的东西就得重新验一遍。**
- `feature` 插件的分类头质量取决于标注样本的数量和覆盖面；本项目提供的是训练工具
  和自检，样本还得自己攒。
- WD14 的模型 batch 维写死为 1，`model.batch_size` 实际不起作用；已实测批处理也没有收益
  （DirectML 单张 101.8 ms，batch 反而更慢）。

---

[← 回到 README](../README.md)