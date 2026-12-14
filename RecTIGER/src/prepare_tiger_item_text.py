"""Build a verified ReChorus item-to-text table for TIGER."""

import argparse
import ast
import csv
import gzip
from html import unescape
import json
from pathlib import Path
import re


def rechorus_rows(directory):
    for split in ('train', 'dev', 'test'):
        with (directory / f'{split}.csv').open(encoding='utf-8', newline='') as source:
            yield from csv.DictReader(source, delimiter='\t')


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as source:
        for line in source:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield ast.literal_eval(line)


def clean(text):
    if isinstance(text, (list, tuple)):
        return ' '.join(filter(None, map(clean, text)))
    if not isinstance(text, str):
        return ''
    return ' '.join(re.sub(r'<[^>]*>', ' ', unescape(text)).split())


def grocery_table(directory, reviews, metadata):
    triples = {(row['reviewerID'], row['asin'], row['unixReviewTime']) for row in records(reviews)}
    users = {value: index for index, value in enumerate(sorted({x[0] for x in triples}), 1)}
    asins = sorted({row[1] for row in triples})
    items = {value: index for index, value in enumerate(asins, 1)}
    expected = {(users[user], items[asin], time) for user, asin, time in triples}
    existing = {(int(row['user_id']), int(row['item_id']), int(row['time']))
                for row in rechorus_rows(directory)}
    if existing != expected:
        raise ValueError(f'Amazon interactions did not match ReChorus: '
                         f'{len(existing - expected)} only in ReChorus, '
                         f'{len(expected - existing)} only in Amazon')
    print(f'Verified {len(existing):,} ReChorus interaction triples against Amazon 2014.', flush=True)

    texts = {}
    for row in records(metadata):
        asin = row['asin']
        if asin in items:
            fields = (row.get('title'), row.get('brand'), row.get('categories'), row.get('description'))
            text = '. '.join(filter(None, map(clean, fields)))
            if text:
                texts.setdefault(asin, text)
    missing = items.keys() - texts.keys()
    if missing:
        raise ValueError(f'{len(missing)} Grocery items have no usable metadata, e.g. {sorted(missing)[:5]}')
    return [(item_id, asin, texts[asin]) for asin, item_id in items.items()]


def movielens_table(directory, movies):
    mapping = json.loads((directory / 'item2newid.json').read_text(encoding='utf-8'))
    observed = {int(row['item_id']) for row in rechorus_rows(directory)}
    if set(mapping.values()) != observed or len(mapping) != len(observed):
        raise ValueError('MovieLens mapping and the observed ReChorus item IDs differ')
    table = []
    with movies.open(encoding='latin-1') as source:
        for line in source:
            movie_id, title, genres = line.rstrip('\r\n').split('::', maxsplit=2)
            if movie_id in mapping:
                table.append((mapping[movie_id], movie_id, f'{title}. Genres: {genres.replace("|", ", ")}'))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_dir', type=Path, required=True)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--movies', type=Path)
    args = parser.parse_args()
    directory = args.dataset_dir
    if args.movies and not (args.reviews or args.metadata):
        rows = movielens_table(directory, args.movies)
    elif args.reviews and args.metadata and not args.movies:
        rows = grocery_table(directory, args.reviews, args.metadata)
    else:
        parser.error('provide --movies for MovieLens, or --reviews and --metadata for Grocery')

    rows.sort()
    observed = {int(row['item_id']) for row in rechorus_rows(directory)}
    if (len(rows) != len(observed) or observed != set(range(1, len(rows) + 1))
            or any(item_id != index for index, (item_id, _, _) in enumerate(rows, 1))):
        raise ValueError('Expected one text row per ReChorus item with contiguous IDs starting at 1')
    output = directory / 'item_texts.csv'
    staged = output.with_suffix('.csv.tmp')
    with staged.open('w', encoding='utf-8', newline='') as target:
        writer = csv.writer(target)
        writer.writerow(('item_id', 'source_item_id', 'text'))
        writer.writerows(rows)
    staged.replace(output)
    print(f'Saved {len(rows):,} item texts to {output}', flush=True)


if __name__ == '__main__':
    main()
