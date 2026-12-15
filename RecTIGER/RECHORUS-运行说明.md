# 用 PowerShell 运行 ReChorus 实验

[实验结果与验证曲线](../README.md)　[Linux / Bash 复现指南](README.md)

## 安装与数据准备

在仓库根目录打开 PowerShell，以下命令共用同一个终端。已有 Python 3.11 或 3.12 环境时，也可以将 `$python` 设为该环境的解释器路径。

```powershell
Set-Location RecTIGER
py -3.11 -m venv .venv
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -m pip install -r requirements.txt
& $python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
$grocery = 'Grocery_and_Gourmet_Food'
$movie = 'MovieLens_1M/ML_1MTOPK'
```

首次克隆后，按下表将文件放入 `RecTIGER/` 下的对应目录。若只训练两条基线，准备两个数据集的三份 CSV 即可。逐个文件的下载地址见 [Bash 指南第 2、3 步](README.md)。

| 目录 | 所需文件 | 来源 |
| --- | --- | --- |
| `data/Grocery_and_Gourmet_Food/` | `train.csv`、`dev.csv`、`test.csv` | [ReChorus](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food) |
| `data/MovieLens_1M/ML_1MTOPK/` | `train.csv`、`dev.csv`、`test.csv`、`item2newid.json` | [RecTIGER](https://github.com/2323top/RecTIGER/tree/bae965a6cf8b1cc0f4f9b10f4689fdcfce0f0d87/data/MovieLens_1M/ML_1MTOPK) |
| `data/Grocery_and_Gourmet_Food/raw/` | `reviews_Grocery_and_Gourmet_Food_5.json.gz`、`meta_Grocery_and_Gourmet_Food.json.gz` | [Amazon 2014](https://snap.stanford.edu/data/amazon/productGraph/) |
| `data/MovieLens_1M/ml-1m/` | `movies.dat` | [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) |

## 生成语义 ID

已经为相同数据划分生成 `item_codes_rqvae.npy` 时，跳过本节。以下命令先下载 Sentence-T5 Base，再对齐原始文本、生成向量并训练 RQ-VAE。量化脚本会拒绝覆盖已有的 `.npy` 输出文件。

```powershell
& $python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/sentence-t5-base', revision='fc5d4628481afbbaaacd7af6bb07cf9d3865f781', local_dir='pretrained/sentence-t5-base', allow_patterns=['*.json', 'model.safetensors', '2_Dense/model.safetensors'])"
& $python src/prepare_tiger_item_text.py --dataset_dir "data/$grocery" `
    --reviews "data/$grocery/raw/reviews_Grocery_and_Gourmet_Food_5.json.gz" `
    --metadata "data/$grocery/raw/meta_Grocery_and_Gourmet_Food.json.gz"
& $python src/prepare_tiger_item_text.py --dataset_dir "data/$movie" `
    --movies 'data/MovieLens_1M/ml-1m/movies.dat'

foreach ($dataset in @($grocery, $movie)) {
    $dir = "data/$dataset"
    & $python src/encode_tiger_items.py --dataset_dir $dir `
        --model_dir pretrained/sentence-t5-base --max_tokens 128
    if ($LASTEXITCODE -ne 0) { throw "编码失败 $dataset" }
    & $python src/train_tiger_codes.py --embeddings "$dir/item_embeddings.npy" `
        --output "$dir/item_codes_rqvae.npy" --epochs 100 --batch_size 512 --seed 0
    if ($LASTEXITCODE -ne 0) { throw "量化失败 $dataset" }
}
```

## 统一训练与评估

以下命令按顺序运行六组实验。若只需要一组，将外层循环的集合改成 `@($grocery)` 或 `@($movie)`，并在内层集合中只保留目标模型。每组的日志和权重分别写入 `runs/` 下对应目录的 `train.log` 和 `model.pt`。

```powershell
$common = @(
    '--path', 'data', '--gpu', '0', '--num_workers', '0', '--regenerate', '1',
    '--random_seed', '0', '--epoch', '50', '--early_stop', '8',
    '--batch_size', '128', '--eval_batch_size', '8', '--history_max', '20',
    '--test_all', '0', '--topk', '5,10', '--metric', 'NDCG,HR',
    '--main_metric', 'NDCG@10', '--save_final_results', '0'
)
$runId = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
foreach ($dataset in @($grocery, $movie)) {
    foreach ($model in @('SASRec', 'GRU4Rec', 'TIGER')) {
        $run = "runs/$runId/$dataset/$model"
        $extra = @()
        if ($model -eq 'TIGER') {
            $extra = @('--tiger_code_path', 'item_codes_rqvae.npy',
                       '--save_converted_codes', '0', '--max_len', '80')
        }
        & $python src/main.py --dataset $dataset --model_name $model @common @extra `
            --log_file "$run/train.log" --model_path "$run/model.pt"
        if ($LASTEXITCODE -ne 0) { throw "训练失败 $dataset $model" }
    }
}
Get-ChildItem "runs/$runId" -Recurse -Filter train.log |
    Select-String -Pattern 'Best Iter\(dev\)|Test After Training'
```

核对日志中的 `Device` 确认实际使用的设备。`Best Iter(dev)` 给出验证集最佳轮次，`Test After Training` 给出最终测试指标。
