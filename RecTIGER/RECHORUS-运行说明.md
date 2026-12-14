# 用 ReChorus 运行 TIGER

本目录基于 [RecTIGER 的固定提交](https://github.com/2323top/RecTIGER/tree/bae965a6cf8b1cc0f4f9b10f4689fdcfce0f0d87)。TIGER、SASRec 和 GRU4Rec 共用 ReChorus 2.0 的 `src/main.py`、数据划分和 Top-K 评估。

| ReChorus 数据集 | `--dataset` |
| --- | --- |
| Amazon Grocery and Gourmet Food | `Grocery_and_Gourmet_Food` |
| MovieLens 1M Top-K | `MovieLens_1M/ML_1MTOPK` |

两套数据的 `train.csv`、`dev.csv` 和 `test.csv` 均已放在 `data/` 下。Grocery 划分来自 [ReChorus 官方仓库](https://github.com/THUwangcy/ReChorus/tree/master/data/Grocery_and_Gourmet_Food)，MovieLens Top-K 是 RecTIGER 随附的处理结果，对应 [ReChorus 的 MovieLens 预处理笔记本](https://github.com/THUwangcy/ReChorus/blob/master/data/MovieLens_1M/MovieLens-1M.ipynb)。运行时会从 CSV 重建读取器缓存。

## 生成语义 ID

Grocery 使用 Amazon 2014 Grocery 5-core 的原始评论和商品元数据。按原笔记本的顺序对 ASIN 和用户 ID 排序编号，再将重建的 `(user_id, item_id, time)` 三元组与 ReChorus 三份 CSV 核对。文本取商品标题、品牌、类别和描述。MovieLens 用 `item2newid.json` 与 `movies.dat` 对齐标题和类型。两套文本表都按 ReChorus 的 `item_id` 排序。[Amazon 2014 数据来源](https://snap.stanford.edu/data/amazon/productGraph/)

`encode_tiger_items.py` 使用 Sentence-T5 Base 的编码器、平均池化、投影和归一化，生成 768 维向量。脚本默认上限是 256 token，本地运行使用 128 token。`train_tiger_codes.py` 对向量做均值中心化和统一缩放，使用三个 256 项码本量化，再添加一位区分碰撞。向量和语义 ID 均按 `item_id` 索引，第 0 行留作填充。[Sentence-T5 Base 模型](https://huggingface.co/sentence-transformers/sentence-t5-base/tree/fc5d4628481afbbaaacd7af6bb07cf9d3865f781) · [RQ-VAE 实现](https://github.com/XiaoLongtaoo/TIGER/tree/f1e30af675a8ffec47220f323581e4aed1aabafa/rqvae)

本地已生成覆盖 Grocery 8,713 个商品和 MovieLens 3,125 部电影的 `item_codes_rqvae.npy`。已有文件可以直接用于后面的训练与评估。重新量化时请将 `--output` 指向新的 `.npy` 路径，避免覆盖现有编码。

从 `RecTIGER` 目录在 Python 3.11 环境中运行以下 PowerShell 命令。原始文件已下载时可直接用本地路径，模型目录需要 `model.safetensors`、`2_Dense/model.safetensors` 和分词器配置。

```powershell
python -m pip install -r requirements.txt
$grocery = 'data/Grocery_and_Gourmet_Food'
$movie = 'data/MovieLens_1M/ML_1MTOPK'
python src/prepare_tiger_item_text.py --dataset_dir $grocery --reviews "$grocery/raw/reviews_Grocery_and_Gourmet_Food_5.json.gz" --metadata "$grocery/raw/meta_Grocery_and_Gourmet_Food.json.gz"
python src/prepare_tiger_item_text.py --dataset_dir $movie --movies 'data/MovieLens_1M/ml-1m/movies.dat'
foreach ($dataDir in @($grocery, $movie)) {
    python src/encode_tiger_items.py --dataset_dir $dataDir --model_dir 'pretrained/sentence-t5-base' --max_tokens 128
    python src/train_tiger_codes.py --embeddings "$dataDir/item_embeddings.npy" --output "$dataDir/item_codes_rqvae.npy"
}
```

## 统一训练与评估

```powershell
Set-Location src
$dataset = 'Grocery_and_Gourmet_Food' # MovieLens 使用 'MovieLens_1M/ML_1MTOPK'
$common = @('--dataset', $dataset, '--gpu', '0', '--num_workers', '0', '--regenerate', '1', '--test_all', '0', '--topk', '5,10', '--history_max', '20')
python main.py --model_name TIGER @common --tiger_code_path item_codes_rqvae.npy --save_converted_codes 0 --max_len 80 --eval_batch_size 4
python main.py --model_name SASRec @common
python main.py --model_name GRU4Rec @common
```

三种模型在同一批预先采样的候选物品上报告 HR 和 NDCG。RecTIGER 在这个入口用 T5 对候选物品的语义 ID 计算序列概率，和论文对全库做 Beam Search 的协议不同。作业结果应注明使用的是 ReChorus 的候选集评估。正式实验请传入 RQ-VAE 编码，缺失编码时仓库自带的占位编码只适合检查程序流程。
