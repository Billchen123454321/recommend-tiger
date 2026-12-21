# 在 ReChorus 中复现六组序列推荐实验

[实验结果与验证曲线](../README.md)　[Windows PowerShell 命令](RECHORUS-运行说明.md)

以下命令使用 Bash，在同一个终端依次执行。只跑 SASRec 或 GRU4Rec 时，完成第 1、2 步即可跳到第 4 步。已有两套数据划分和对应的 `item_codes_rqvae.npy` 时，可以直接从第 1 步进入第 4 步。

## 1. 安装环境

```bash
git clone https://github.com/Billchen123454321/recommend-tiger.git
cd recommend-tiger/RecTIGER
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

后续工作目录均为 `RecTIGER/`。依赖文件适用于 Python 3.11 或 3.12。使用 GPU 时，最后一条命令应显示 `True`。CPU 也能运行，逐个候选计算 TIGER 分数会耗时较长。

正式训练使用 Python 3.12.7、PyTorch 2.5.1+cu124、Transformers 4.57.1、NumPy 2.2.6、pandas 2.3.2、SciPy 1.16.3 和 scikit-learn 1.7.2。若要匹配服务器环境，在 Python 3.12 虚拟环境中用下列命令替代上面的依赖安装步骤。`requirements.txt` 中的 NumPy 和 pandas 版本较新。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install transformers==4.57.1 numpy==2.2.6 pandas==2.3.2 \
    scipy==1.16.3 scikit-learn==1.7.2 PyYAML==6.0.2 tqdm==4.67.1
```

## 2. 下载固定的数据划分

下表的行数按原始文件统计。序列模型会跳过没有历史的交互。数据文件使用制表符分隔，验证集和测试集的 `neg_items` 列保存固定候选。重新采样会改变评估结果。

| 数据集与来源 | `--dataset` | 物品数 | 训练行数 | 验证行数 | 测试行数 |
| --- | --- | ---: | ---: | ---: | ---: |
| [Grocery](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food) | `Grocery_and_Gourmet_Food` | 8,713 | 121,892 | 14,681 | 14,681 |
| [MovieLens 1M Top-K](https://github.com/2323top/RecTIGER/tree/bae965a6cf8b1cc0f4f9b10f4689fdcfce0f0d87/data/MovieLens_1M/ML_1MTOPK) | `MovieLens_1M/ML_1MTOPK` | 3,125 | 568,761 | 2,562 | 2,874 |

以下命令使用 `curl` 下载两套划分和电影编号映射。已有同名文件时会覆盖，请在新克隆的目录执行。

```bash
grocery=data/Grocery_and_Gourmet_Food
movie=data/MovieLens_1M/ML_1MTOPK
rechorus=https://raw.githubusercontent.com/THUwangcy/ReChorus/c164ec4303cc20ddcfbd1b57de366a481811d1e5
rectiger=https://raw.githubusercontent.com/2323top/RecTIGER/bae965a6cf8b1cc0f4f9b10f4689fdcfce0f0d87
mkdir -p "$grocery" "$movie"
for split in train dev test; do
    curl -fL "$rechorus/$grocery/$split.csv" -o "$grocery/$split.csv"
    curl -fL "$rectiger/$movie/$split.csv" -o "$movie/$split.csv"
done
curl -fL "$rectiger/$movie/item2newid.json" -o "$movie/item2newid.json"
```

## 3. 为 TIGER 生成语义 ID

### 对齐物品文本

Grocery 使用 Amazon 2014 的 5-core 评论和商品元数据。脚本根据用户、商品和时间核对全部 151,254 条交互，再提取标题、品牌、类别与描述。MovieLens 使用 `item2newid.json` 将电影原始编号映射到交互表编号，文本由片名和类型组成。[Amazon 2014](https://snap.stanford.edu/data/amazon/productGraph/) 与 [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/)

```bash
amazon=https://snap.stanford.edu/data/amazon/productGraph/categoryFiles
mkdir -p "$grocery/raw"
for file in reviews_Grocery_and_Gourmet_Food_5.json.gz meta_Grocery_and_Gourmet_Food.json.gz; do
    curl -fL "$amazon/$file" -o "$grocery/raw/$file"
done
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o data/MovieLens_1M/ml-1m.zip
python -m zipfile -e data/MovieLens_1M/ml-1m.zip data/MovieLens_1M

python src/prepare_tiger_item_text.py --dataset_dir "$grocery" \
    --reviews "$grocery/raw/reviews_Grocery_and_Gourmet_Food_5.json.gz" \
    --metadata "$grocery/raw/meta_Grocery_and_Gourmet_Food.json.gz"
python src/prepare_tiger_item_text.py --dataset_dir "$movie" \
    --movies data/MovieLens_1M/ml-1m/movies.dat
```

### 编码与量化

先下载 [Sentence-T5 Base 固定版本](https://huggingface.co/sentence-transformers/sentence-t5-base/tree/fc5d4628481afbbaaacd7af6bb07cf9d3865f781)。编码器从本地加载分词器、主模型和 `2_Dense` 投影层。`huggingface_hub` 随 Transformers 安装。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "sentence-transformers/sentence-t5-base",
    revision="fc5d4628481afbbaaacd7af6bb07cf9d3865f781",
    local_dir="pretrained/sentence-t5-base",
    allow_patterns=["*.json", "model.safetensors", "2_Dense/model.safetensors"],
)
PY

for dir in "$grocery" "$movie"; do
    python src/encode_tiger_items.py --dataset_dir "$dir" \
        --model_dir pretrained/sentence-t5-base --max_tokens 128
    python src/train_tiger_codes.py --embeddings "$dir/item_embeddings.npy" \
        --output "$dir/item_codes_rqvae.npy" --epochs 100 --batch_size 512 --seed 0
done
```

每套数据依次生成 `item_texts.csv`、`item_embeddings.npy` 和 `item_codes_rqvae.npy`。编码器输出 768 维向量。RQ-VAE 对中心化和统一缩放后的向量做三级残差量化，每级 256 个码字，第四位用于区分前三位相同的物品。

编码数组第 0 行为填充，第 i 行对应 `item_id=i`。Grocery 的预期形状为 `(8714, 4)`，MovieLens 为 `(3126, 4)`。量化脚本要求输出路径尚不存在。重新训练量化器时使用新的输出路径，并在训练命令中指定对应文件。

## 4. 训练与评估

在 `RecTIGER/` 下定义以下 Bash 函数。每次调用都新建一个输出目录。`--regenerate 1` 会重建数据读取器缓存，同一数据集的实验请按顺序运行。

```bash
run_model() {
    local model=$1 dataset=$2 run_dir
    shift 2
    mkdir -p runs
    run_dir=$(mktemp -d "runs/$model-${dataset##*/}-XXXXXX") || return 1
    echo "$run_dir"
    python src/main.py --model_name "$model" --dataset "$dataset" --path data \
        --gpu 0 --num_workers 0 --regenerate 1 --random_seed 0 \
        --epoch 50 --early_stop 8 --batch_size 128 --eval_batch_size 8 \
        --history_max 20 --test_all 0 --topk 5,10 --metric NDCG,HR \
        --main_metric NDCG@10 --save_final_results 0 \
        --log_file "$run_dir/train.log" --model_path "$run_dir/model.pt" "$@"
}
```

先跑一组 Grocery 上的 SASRec 验证环境，或直接使用下方循环跑全部六组。

```bash
run_model SASRec Grocery_and_Gourmet_Food
```

```bash
for dataset in Grocery_and_Gourmet_Food MovieLens_1M/ML_1MTOPK; do
    run_model SASRec "$dataset" || break
    run_model GRU4Rec "$dataset" || break
    run_model TIGER "$dataset" --tiger_code_path item_codes_rqvae.npy \
        --save_converted_codes 0 --max_len 80 || break
done
```

每条历史最多取 20 件物品，TIGER 对应 80 个词元。`--tiger_code_path` 相对于各自的数据集目录解析。显式传入该参数可以在文件缺失时立即报错，避免误用调试编码。三种模型均使用 Adam，学习率为 0.001。

`TIGER.py` 默认开启对齐原论文的三处修复（`--compact_vocab 1 --preserve_t5_init 1 --cache_encoder_in_eval 1`）；如需复现上游原版基线行为，可显式传入 `--compact_vocab 0 --preserve_t5_init 0 --cache_encoder_in_eval 0`；如需开启原论文第 3.2 节的哈希用户 ID 前缀词元消融，可追加 `--use_user_id 1 --num_user_tokens 2000`。

## 5. 核对结果

每个运行目录下的 `model.pt` 是按验证集 NDCG@10 保存的模型，`train.log` 记录训练过程。用以下命令提取最佳轮次及最终测试指标。

```bash
grep -H -E 'Best Iter\(dev\)|Test After Training' runs/*/train.log
```

对照[首页结果表](../README.md)时，请按指标名称读取数值。`Epoch` 行中的 `dev` 是验证结果，`Test After Training` 是加载最佳模型后计算的测试结果。日志开头的 `Test Before Training` 对应随机初始化的模型。
