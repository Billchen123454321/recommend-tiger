# TIGER 序列推荐复现

本项目在 ReChorus 2.0 中复现 TIGER 的语义 ID 构建和下一物品预测，在 Amazon Grocery 与 MovieLens 1M Top-K 上与 SASRec、GRU4Rec 比较。每套数据比较 TIGER 原版、TIGER-Fixed、SASRec 和 GRU4Rec，四组共用数据划分、候选列表和评估代码。

[复现实验（Bash）](RecTIGER/README.md)　[Windows 运行说明](RecTIGER/RECHORUS-运行说明.md)　[原论文](TIGER-NeurIPS-2023.pdf)　[补充材料](TIGER-NeurIPS-2023-Supplemental.pdf)

## 实验结果

**默认运行 TIGER-Fixed。** 两个 TIGER 版本共用 `--model_name TIGER`，由命令行开关区分。[Bash](RecTIGER/README.md) 和 [PowerShell](RecTIGER/RECHORUS-运行说明.md) 指南均提供八组实验的命令。

每组实验按验证集 NDCG@10 选择最佳轮次，下表报告对应模型的**测试集**指标。各列数值越高越好，粗体标出同一数据集内的最高值。

| 数据集 | 模型 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | 最佳轮次 / 总轮次 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Grocery | TIGER（原版） | 0.2688 | 0.3752 | 0.1863 | 0.2208 | 49 / 50 |
| Grocery | TIGER-Fixed | 0.3073 | 0.4091 | 0.2144 | 0.2473 | 35 / 35 |
| Grocery | SASRec | **0.3678** | **0.4628** | **0.2647** | **0.2954** | 3 / 10 |
| Grocery | GRU4Rec | 0.3493 | 0.4547 | 0.2480 | 0.2822 | 32 / 39 |
| MovieLens 1M | TIGER（原版） | 0.3406 | 0.5049 | 0.2305 | 0.2837 | 19 / 26 |
| MovieLens 1M | TIGER-Fixed | 0.3873 | 0.5466 | 0.2652 | 0.3166 | 10 / 17 |
| MovieLens 1M | SASRec | **0.5320** | **0.6740** | **0.3936** | **0.4394** | 14 / 21 |
| MovieLens 1M | GRU4Rec | 0.5292 | 0.6729 | 0.3830 | 0.4293 | 17 / 24 |

相对原版，TIGER-Fixed 的测试 NDCG@10 在 Grocery 上提高 **12.0%**，在 MovieLens 上提高 **11.6%**。两套数据上，SASRec 的四项指标均为最高，GRU4Rec 均为第二。

原版 TIGER 与 SASRec 的差距集中在前五名。以 Grocery 为例，TIGER 的前五命中率低 9.90 个百分点，但第 6 至 10 名的命中占比高 1.14 个百分点，前十命中率的差距因此缩小到 8.76 个百分点。

### 原版 TIGER 与两条基线的验证曲线

![六组实验的验证集 NDCG@10 随轮次变化，圆点标出各模型的最佳轮次](RecTIGER/docs/_static/validation-ndcg10.png)

图中只包含原版 TIGER、SASRec 和 GRU4Rec 的六组实验，共 170 轮验证记录。两幅图的坐标范围不同。TIGER 在 Grocery 上从第 8 轮的 0.1594 升到第 49 轮的 0.2622，在 MovieLens 上第 8 轮已达到 0.2846，距离第 19 轮的峰值只差 0.0021。

### TIGER-Fixed 的三项改动

| [模型开关](RecTIGER/src/models/sequential/TIGER.py) | 开启后的行为 |
| --- | --- |
| `--compact_vocab 1` | 按语义 ID 分配词表。Grocery 的词表从 8,715 缩至 1,025，MovieLens 从 3,127 缩至 1,025。两套数据的模型均有 4,590,848 个可训练参数。 |
| `--preserve_t5_init 1` | 保留 T5 的原生初始化，跳过 ReChorus 对线性层和嵌入层的二次初始化。 |
| `--cache_encoder_in_eval 1` | 评估时每条历史只编码一次，100 个候选共享编码器输出，解码器仍分别打分。 |

Grocery 上，修复版第 5 轮的验证 NDCG@10 为 0.2660，超过原版第 49 轮的峰值 0.2622。MovieLens 上，修复版第 1 轮为 0.2883，超过原版第 19 轮的峰值 0.2867。词表和初始化同时改动，本次结果无法区分二者对精度的独立贡献。

![修复前后双数据集测试集指标与 Grocery 收敛曲线对比](RecTIGER/docs/_static/tiger-fix-comparison.png)

### 验证耗时与用户 ID 对照

下表记录同一批 Grocery 验证样本的耗时。固定评估批量为 8 时，同卡提速为 **2.52×–3.27×**。最后一列还改变了批量，单独列出。

| GPU | 优化前，批量 8 | 优化后，批量 8 | 同批量提速 | 优化后，批量 32 |
| --- | ---: | ---: | ---: | ---: |
| RTX 4060 | 267.7 秒 | 106.3 秒 | 2.52× | 68.2 秒 |
| Tesla T4 | 312.1 秒 | 95.3 秒 | 3.27× | 90.6 秒 |

上述测速记录中，缓存前后最大打分误差为 `7.629e-6`，所测候选排序一致。当前代码在缓存开关关闭时仍会尝试向量化查表。完整的优化前推理路径见[原版提交](https://github.com/Billchen123454321/recommend-tiger/tree/c6a669e145d200de115197ca22fc2e92a9382e6a)。

另在 MovieLens 上做了 10 轮验证集对照。开启 `--use_user_id 1 --num_user_tokens 2000` 后，第 1 轮 NDCG@10 从 0.2883 升至 0.2945，第 10 轮从 0.3240 降至 0.3118。该对照未计入八组测试结果，尚不能确定差异的原因。

### 评估范围

- 每条验证和测试记录含 1 个正样本和 99 个预采样负样本。Grocery 部分负样本重复，评估保留原文件的 100 个候选位置，按记录取平均。
- HR@K 统计正样本进入前 K 名的比例。NDCG@K 对命中位置按 `1 / log₂(排名 + 1)` 加权，未命中计零。
- TIGER 根据历史对每个候选的四位语义 ID 计算条件对数概率之和。原论文通过束搜索生成物品编码，本实验衡量固定候选集内的排序能力。两种协议的数值不宜直接比较。
- 原版 TIGER、SASRec 和 GRU4Rec 的六组实验使用单张 A800，最多训练 50 轮。TIGER-Fixed 在 Grocery 上使用 RTX 4060，最多训练 35 轮，在 MovieLens 上使用 Colab Tesla T4，第 17 轮早停。
- 每组仅运行一次，随机种子为 0。两版 TIGER 均使用 `label_smoothing=0`，主实验关闭用户 ID。不同设备和软件版本下的结果可能略有差异。

## 复现路径

仓库提供源代码、预处理笔记本和结果图，未附训练权重、修复版完整日志或原始测速日志。首次运行需下载数据，TIGER 还需要离线生成语义 ID。已有对应文件时可跳过准备步骤。

| 目标 | 所需文件与操作 |
| --- | --- |
| 训练 SASRec 或 GRU4Rec | 在对应数据集目录放入 `train.csv`、`dev.csv`、`test.csv`，然后运行基线 |
| 训练 TIGER | 在同一目录准备 `item_codes_rqvae.npy`，每个物品一组四位编码 |
| 从原始文本生成编码 | 对齐商品或电影编号，用 Sentence-T5 Base 生成 768 维向量，训练三级 RQ-VAE 并追加一位消歧编号 |

下载地址、文件布局、训练命令和日志读取方法见 [实验复现指南](RecTIGER/README.md)。

## 代码与来源

| 模块 | 入口 |
| --- | --- |
| 物品文本、向量与语义 ID | [文本对齐](RecTIGER/src/prepare_tiger_item_text.py)、[Sentence-T5 编码](RecTIGER/src/encode_tiger_items.py)、[残差量化](RecTIGER/src/train_tiger_codes.py) |
| 语义 ID 校验与位置偏移 | [TIGERReader](RecTIGER/src/helpers/TIGERReader.py) |
| 序列推荐模型 | [TIGER](RecTIGER/src/models/sequential/TIGER.py)、[SASRec](RecTIGER/src/models/sequential/SASRec.py)、[GRU4Rec](RecTIGER/src/models/sequential/GRU4Rec.py) |
| 训练与评估 | [统一入口](RecTIGER/src/main.py)、[BaseRunner](RecTIGER/src/helpers/BaseRunner.py) |

复现论文为 Rajput 等人的 *Recommender Systems with Generative Retrieval*（NeurIPS 2023）。[论文主页](https://proceedings.neurips.cc/paper_files/paper/2023/hash/20dcab0f14046a5c6b02b61da9f13229-Abstract.html)

代码基于 [ReChorus](https://github.com/THUwangcy/ReChorus) 和 [RecTIGER 的固定版本](https://github.com/2323top/RecTIGER/tree/bae965a6cf8b1cc0f4f9b10f4689fdcfce0f0d87)，量化模块来自 [XiaoLongtaoo/TIGER](https://github.com/XiaoLongtaoo/TIGER/tree/f1e30af675a8ffec47220f323581e4aed1aabafa/rqvae)。本项目补充了两套数据的文本对齐、语义 ID 生成与校验，并统一了三种模型的实验设置。许可条款见 [框架许可证](RecTIGER/LICENSE) 和 [量化模块许可证](RecTIGER/src/vendor/tiger_rqvae/LICENSE)。
