"""Train a residual quantizer and export item-indexed codes for TIGERReader."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vendor.tiger_rqvae.models.rqvae import RQVAE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embeddings', type=Path, required=True,
                        help='Numeric .npy with row 0 reserved and row i for item_id i')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--codebook_k', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.codebook_k < 2:
        parser.error('epochs must be positive and codebook_k must be at least 2')
    if args.batch_size < args.codebook_k:
        parser.error('batch_size must be at least codebook_k for k-means initialization')
    if args.output.suffix != '.npy' or args.output.exists():
        parser.error('output must be a new .npy path')

    embeddings = np.load(args.embeddings, allow_pickle=False).astype(np.float32)
    if (embeddings.ndim != 2 or embeddings.shape[0] <= args.codebook_k
            or embeddings.shape[1] == 0 or np.any(embeddings[0] != 0)
            or not np.isfinite(embeddings).all()):
        parser.error('embeddings must have a zero padding row, at least codebook_k items, '
                     'and finite values')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    content = embeddings[1:]
    centered = content - content.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.mean(centered ** 2))
    if not np.isfinite(scale) or scale <= 0:
        parser.error('item embeddings must contain variation')
    # Centering and one shared scale preserve pairwise distances up to a constant.
    items = torch.from_numpy(centered / scale)
    batches = DataLoader(items, batch_size=args.batch_size, shuffle=True)
    model = RQVAE(in_dim=items.shape[1], num_emb_list=[args.codebook_k] * 3,
                  e_dim=32, layers=[512, 256, 128], kmeans_init=True,
                  sk_epsilons=[0.0] * 3).to(device)
    initialization_count = min(len(items), args.batch_size * 4)
    with torch.no_grad():
        initialization_items = items[torch.randperm(len(items))[:initialization_count]]
        model(initialization_items.to(device), use_sk=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch in batches:
            batch = batch.to(device)
            optimizer.zero_grad()
            reconstructed, quantization_loss, _ = model(batch, use_sk=False)
            loss, _ = model.compute_loss(reconstructed, quantization_loss, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        print(f'Epoch {epoch + 1}: loss={total_loss / len(items):.6f}', flush=True)

    model.eval()
    indices = torch.cat([
        model.get_indices(batch.to(device)).cpu()
        for batch in DataLoader(items, batch_size=args.batch_size)
    ]).numpy()
    codes = np.zeros((len(items) + 1, 4), dtype=np.int32)
    codes[1:, :3] = indices
    occurrences = Counter()
    for item_id, prefix in enumerate(map(tuple, indices), start=1):
        collision_token = occurrences[prefix]
        if collision_token >= args.codebook_k:
            raise ValueError('An RQ-VAE prefix has more items than codebook_k. '
                             'Retrain the quantizer or increase codebook_k.')
        codes[item_id, 3] = collision_token
        occurrences[prefix] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as output:
        np.save(output, codes, allow_pickle=False)
    print('Used entries per codebook:', [len(np.unique(indices[:, i])) for i in range(indices.shape[1])])
    print(f'Saved {len(items)} item codes to {args.output}')


if __name__ == '__main__':
    main()
