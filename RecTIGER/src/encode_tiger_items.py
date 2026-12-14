"""Encode ReChorus item texts with the Sentence-T5 Base checkpoint."""

import argparse
import csv
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, T5EncoderModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--model_dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_tokens', type=int, default=256)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1 or not 1 <= args.max_tokens <= 256:
        parser.error('threads and batch_size must be positive and max_tokens must be in [1, 256]')

    with (args.dataset_dir / 'item_texts.csv').open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source))
    if not rows or any(int(row['item_id']) != i or not row['text'].strip()
                       for i, row in enumerate(rows, 1)):
        raise ValueError('Expected nonempty item texts sorted by contiguous item_id starting at 1')

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
    encoder = T5EncoderModel.from_pretrained(args.model_dir, local_files_only=True,
                                             use_safetensors=True, torch_dtype=torch.float32).to(device).eval()
    # Sentence-T5 applies a learned linear projection after masked mean pooling.
    projection = load_file(str(args.model_dir / '2_Dense' / 'model.safetensors'))
    weight = projection['linear.weight'].to(device=device, dtype=torch.float32)
    bias = projection.get('linear.bias')
    if bias is not None:
        bias = bias.to(device=device, dtype=torch.float32)

    inputs = tokenizer([row['text'] for row in rows], truncation=True, max_length=args.max_tokens,
                       return_attention_mask=False)['input_ids']
    order = sorted(range(len(inputs)), key=lambda index: len(inputs[index]))
    vectors = np.zeros((len(inputs) + 1, weight.shape[0]), dtype=np.float32)
    print(f'Encoding {len(inputs):,} items in {args.dataset_dir}', flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start:start + args.batch_size]
            batch = tokenizer.pad({'input_ids': [inputs[i] for i in batch_indices]},
                                  return_attention_mask=True, return_tensors='pt').to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors[np.array(batch_indices) + 1] = F.normalize(F.linear(pooled, weight, bias)).cpu().numpy()
            completed = start + len(batch_indices)
            if start % (20 * args.batch_size) == 0 or completed == len(order):
                print(f'Encoded {completed:,}/{len(inputs):,}', flush=True)

    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors[1:], axis=1), 1, atol=1e-5):
        raise ValueError('Invalid Sentence-T5 embeddings')
    output = args.dataset_dir / 'item_embeddings.npy'
    staged = output.with_suffix('.npy.tmp')
    with staged.open('wb') as target:
        np.save(target, vectors, allow_pickle=False)
    staged.replace(output)
    print(f'Saved {vectors.shape} to {output}', flush=True)


if __name__ == '__main__':
    main()
