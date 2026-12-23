# 在 ReChorus 中复现八组序列推荐实验

[实验结果与验证曲线](../README.md)　[Windows PowerShell 命令](RECHORUS-运行说明.md)

以下命令使用 Bash，在同一个终端依次执行。只跑 SASRec 或 GRU4Rec 时，完成第 1、2 步即可跳到第 4 步。已有两套数据划分和对应的 `item_codes_rqvae.npy` 时，可以直接从第 1 步进入第 4 步。

## 1. 安装环境

```bash
git clone --branch main https://github.com/Billchen123454321/recommend-tiger.git
cd recommend-tiger/RecTIGER
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

后续工作目录均为 `RecTIGER/`。依赖文件适用于 Python 3.11 或 3.12。使用 GPU 时，最后一条命令应显示 `True`。CPU 也能运行，逐个候选计算 TIGER 分数会耗时较长。

原版六组 A800 实验使用 Python 3.12.7、PyTorch 2.5.1+cu124、Transformers 4.57.1、NumPy 2.2.6、pandas 2.3.2、SciPy 1.16.3 和 scikit-learn 1.7.2。若要匹配服务器环境，在 Python 3.12 虚拟环境中用下列命令替代上面的依赖安装步骤。`requirements.txt` 中的 NumPy 和 pandas 版本较新。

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

在 `RecTIGER/` 下执行。两套数据各运行 SASRec、GRU4Rec、TIGER 原版和 TIGER-Fixed。两版 TIGER 使用同一模型类，下面的函数按实验名设置开关。每次调用都创建独立输出目录。`--regenerate 1` 会重建读取器缓存，请按顺序运行同一数据集的实验。

| 实验名 | 词表紧凑化 / 保留初始化 / 缓存 | 最大轮数 |
| --- | --- | --- |
| `SASRec`、`GRU4Rec` | 无 | 50 |
| `TIGER` | 0 / 0 / 0 | 50 |
| `TIGER-Fixed` | 1 / 1 / 1 | Grocery 35，MovieLens 50 |
| `TIGER-UserID`（可选） | 1 / 1 / 1，另加 2,000 桶用户词元 | MovieLens 10 |

```bash
run_model() {
    local variant=$1 dataset=$2 model=$1 epochs=50 fixed=0 user_id=0 run_dir
    local -a extra=()
    case "$variant" in
        SASRec|GRU4Rec) ;;
        TIGER|TIGER-Fixed|TIGER-UserID)
            model=TIGER
            if [[ $variant != TIGER ]]; then fixed=1; fi
            if [[ $variant == TIGER-Fixed && $dataset == Grocery_and_Gourmet_Food ]]; then
                epochs=35
            elif [[ $variant == TIGER-UserID ]]; then
                epochs=10
                user_id=1
            fi
            extra=(--tiger_code_path item_codes_rqvae.npy --save_converted_codes 0
                   --max_len 80 --compact_vocab "$fixed" --preserve_t5_init "$fixed"
                   --cache_encoder_in_eval "$fixed" --use_user_id "$user_id" --num_user_tokens 2000)
            ;;
        *) echo "Unknown variant: $variant" >&2; return 2 ;;
    esac
    mkdir -p runs || return 1
    run_dir=$(mktemp -d "runs/$variant-${dataset##*/}-XXXXXX") || return 1
    echo "$run_dir"
    python src/main.py --model_name "$model" --dataset "$dataset" --path data \
        --gpu 0 --num_workers 0 --regenerate 1 --random_seed 0 \
        --epoch "$epochs" --early_stop 8 --batch_size 128 --eval_batch_size 8 \
        --history_max 20 --test_all 0 --topk 5,10 --metric NDCG,HR \
        --main_metric NDCG@10 --save_final_results 0 \
        --log_file "$run_dir/train.log" --model_path "$run_dir/model.pt" "${extra[@]}"
}
```

运行首页的八组实验。只跑一组时，可直接调用 `run_model TIGER-Fixed Grocery_and_Gourmet_Food`。

```bash
for dataset in Grocery_and_Gourmet_Food MovieLens_1M/ML_1MTOPK; do
    for variant in SASRec GRU4Rec TIGER TIGER-Fixed; do
        run_model "$variant" "$dataset" || break 2
    done
done
```

可选的用户 ID 对照单独运行。比较它与 MovieLens 的 TIGER-Fixed 在第 1、10 轮的 `dev` 指标。

```bash
run_model TIGER-UserID MovieLens_1M/ML_1MTOPK
```

所有实验使用 Adam，学习率为 0.001。每条历史最多取 20 件物品，TIGER 对应 80 个词元，开启用户 ID 后再加一个词元。`--tiger_code_path` 相对于数据集目录解析，缺少指定文件时会报错。

直接调用 `src/main.py --model_name TIGER` 时三个开关默认全开。上面函数中的 `TIGER` 显式关闭三项修复以复现原版模型。向量化查表仍可生效，需要测量原版耗时时请使用 [c6a669e](https://github.com/Billchen123454321/recommend-tiger/tree/c6a669e145d200de115197ca22fc2e92a9382e6a) 的完整代码。

## 5. 核对结果

每个运行目录下的 `model.pt` 是按验证集 NDCG@10 保存的模型，`train.log` 记录训练过程。用以下命令提取最佳轮次及最终测试指标。

```bash
grep -H -E 'Best Iter\(dev\)|Test After Training' runs/*/train.log
```

在两版 TIGER 的日志中核对 `compact_vocab`、`preserve_t5_init`、`cache_encoder_in_eval` 和 `use_user_id`。如果缺少这些参数，请检查是否仍在使用旧版代码。

对照[首页结果表](../README.md)时，请按指标名称读取数值。`Epoch` 行中的 `dev` 是验证结果，`Test After Training` 是加载最佳模型后计算的测试结果。日志开头的 `Test Before Training` 对应随机初始化的模型。
