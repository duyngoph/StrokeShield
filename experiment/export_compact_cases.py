"""Export a balanced, reproducible test panel for the three ControlNet arms."""
import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random

from PIL import Image

from compact_dataset import CompactSketchDataset, EVAL_VARIANTS, PROJECT, open_db

def allocate(db, count, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    with closing(open_db(db)) as conn:
        for idx, category in conn.execute("SELECT idx,category FROM sketches WHERE split='test' ORDER BY idx"):
            groups[category].append(idx)
    if not 1 <= count <= sum(map(len, groups.values())):
        raise ValueError('Choose 1 to the total number of test drawings.')
    for indices in groups.values():
        rng.shuffle(indices)
    sources = []
    while len(sources) < count:
        categories = [k for k, indices in groups.items() if indices]
        rng.shuffle(categories)
        for category in categories:
            sources.append(groups[category].pop())
            if len(sources) == count:
                break
    return sources


def save_tensor(path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part.png')
    Image.fromarray(tensor[0].numpy()).save(temp)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=PROJECT / 'data/quickdraw_100k/sketches.sqlite3')
    p.add_argument('--data', type=Path, default=PROJECT / 'data/quickdraw_100k/evaluation')
    p.add_argument('--runs-root', type=Path, default=PROJECT / 'runs/quickdraw_100k')
    p.add_argument('--count', type=int, default=120)
    p.add_argument('--seed', type=int, default=342)
    args = p.parse_args()
    sources = allocate(args.db, args.count, args.seed)
    variants = EVAL_VARIANTS[1:]
    ds = CompactSketchDataset(args.db, 'test', seed=args.seed, source_indices=sources, variants=variants)
    index_rng = random.Random(args.seed + 1)
    generation_rng = random.Random(args.seed + 2)
    rows = []
    variants_in_block = []
    args.runs_root.mkdir(parents=True, exist_ok=True)
    manifest = args.runs_root / 'cases.jsonl'
    settings = args.runs_root / 'case_export.json'
    # Distinct directories protect against accidentally mixing prior generations with new cases.
    with args.db.open('rb') as db_file:
        signature = dict(db_sha256=hashlib.file_digest(db_file, 'sha256').hexdigest(),
                         count=args.count, seed=args.seed, size=512)
    if settings.exists() and json.loads(settings.read_text()) != signature:
        p.error('This run already references a different case selection. Choose another --runs-root and --data.')
    if manifest.exists() and not settings.exists():
        p.error('Output manifest already exists without export settings. Choose another --runs-root.')
    data_settings = args.data / 'case_export.json'
    if data_settings.exists() and json.loads(data_settings.read_text()) != signature:
        p.error('Data directory already references another case selection. Choose a new --data path.')
    for pos in range(len(sources)):
        if pos % len(variants) == 0:
            variants_in_block = list(range(len(variants)))
            index_rng.shuffle(variants_in_block)
        index = pos * len(variants) + variants_in_block[pos % len(variants)]
        entry = ds[index]
        row = ds.metadata(index)
        key = f"{row['id']}_{row['corruption']}_{row['severity']}"
        names = dict(source=f'corrupted/{key}.png', clean=f"clean/{row['id']}.png",
                     changed_mask=f'changed_masks/{key}.png')
        for filename, tensor in [(names['source'],entry['input']), (names['clean'],entry['target']),
                                 (names['changed_mask'],entry['changed_label'])]:
            save_tensor(args.data / filename, tensor)
        rows.append(dict(row, **names, dataset='quickdraw', condition_type='human_sketch',
                         prompt_source='category_template', target=None, case_id=key,
                         generation_seed=generation_rng.randrange(2**31)))
    temp = manifest.with_suffix('.part')
    temp.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    settings.write_text(json.dumps(signature, indent=2))
    data_settings.write_text(json.dumps(signature, indent=2))
    temp.replace(manifest)
    print(f'{len(rows)} distinct test drawings, {len(set(r["category"] for r in rows))} categories: {manifest}')


if __name__ == '__main__':
    main()
