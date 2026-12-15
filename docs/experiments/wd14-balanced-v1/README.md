# WD14 四类平衡扩容实验

## 数据

新增 2,000 张，截图、插画、梗图、照片各 500 张。基线训练集 8,729 张，加入后 10,729 张。两个模型使用同一 WD14 编码器、三头 MLP 架构、种子 0/1/2 和 0.50 弃权门槛。

| 类别 | 新增训练来源 | 新测试来源 |
|---|---|---|
| 截图 | 500 张真实 Enrico Android 界面，排除官方标记的截图异常 | 20 张 Desktop UI 桌面截图 |
| 插画 | 500 张旧项目归档插画，排除前一模型已采用的样本 | 40 张旧归档评测插画 |
| 梗图 | 500 张 ChineseBQB，固定 Git 提交 | 35 张 ChineseBQB，与新增训练按不同主题目录分开 |
| 照片 | 180 张 TrashNet、280 张手势实拍、40 张旧 COCO 照片 | 60 张 COCO128 的 COCO train2017 原图 |

先冻结 155 张测试及其内容哈希，再做训练筛选。对现有 kind8、上一轮新增训练和本轮测试/训练候选执行精确哈希、pHash 汉明距离 ≤5、WD14 余弦相似度 >0.98 检查。正式数据清单共 2,155 个唯一路径和 SHA-256，已逐张核验原图字节。原图留在本地数据目录；公开提交仅保留来源、清单、实验和模型。

这套 155 张测试集使用旧归档插画和不同主题的 ChineseBQB。它适合检验同批样本上的变化，但来源不全独立。原始 T2 和历史 ScreenSpot T3 未取得，本轮没有这两套数据的成绩。

## 结果

| 评测 | 上轮配额版 | 新增四类各 500 张 |
|---|---:|---:|
| T1 全量准确率 | 1866/2086，89.45% | 1854/2086，88.88% |
| T1 Macro-F1 | 90.44% | 90.29% |
| T1 截图召回 | 105/113 | 107/113 |
| T1 梗图召回 | 1022/1112 | 1008/1112 |
| 新冻结测试集 | 149/155，96.13% | 147/155，94.84% |
| 新冻结测试集弃权 | 0 | 1 |

在训练预算、编码器和模型架构固定的情况下，均匀增加类别数量带来了截图召回收益，但损失了整体表现。新增训练照片中手势和回收物占 460/500，新梗图集中来自一个数据源。这些是来源偏差的可检验假设；本实验没有单独分离来源与样本数量的影响。模型只作为实验候选，不替换生产插件。

ONNX 与训练端在全量 T1 和新测试图上的概率最大差为 3.58e-7。原分类服务逐类用实际图片检查，均能加载候选并复现对应预测。

## 复核

- `intake_summary.json` 为数量及去重结果，`training_metrics.json` 为冻结评测结果。
- 在项目根目录运行 `python docs/experiments/wd14-balanced-v1/verify_manifests.py .` 验证清单。具备本地数据时传入 `--verify-images` 同时复核每张原图的 SHA-256。
- `candidate` 内为 768 维 WD14 实验插件。它放在实验目录，不会被产品插件目录自动加载。
- 独立实验包保留数据准备、下载恢复、训练脚本和逐图预测。重跑训练需要以前的冻结特征、基线或将其重提取恢复，使用 `plan.json` 中的来源和抽样设置。

来源：[Enrico 项目](https://github.com/luileito/enrico) · [ChineseBQB 提交](https://github.com/zhaoolee/ChineseBQB/tree/85f369bb520c44147c7bfc7ee1abf77cface46d1) · [TrashNet](https://github.com/garythung/trashnet) · [手势照片](https://github.com/ardamavi/Sign-Language-Digits-Dataset) · [Desktop UI 评测](https://github.com/waltteri/desktop-ui-dataset) · [COCO128](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco128.yaml)。
