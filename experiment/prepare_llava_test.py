"""Fix the full test assignment and the paired 260-drawing generation panel."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path

from PIL import Image

from compact_dataset import open_db
from train_llava_repair import OneView, ROOT, file_sha256


def encoded_rows(rows):
    return ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows)


def write_fixed(path, value):
    if path.exists():
        if path.read_text() != value:
            raise ValueError(f'Existing prespecified manifest differs: {path}')
        return
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(value)
    tmp.replace(path)


def verify_pilot_isolation(db):
    with closing(open_db(db)) as con:
        test = con.execute("SELECT key_id,raster_sha256 FROM sketches WHERE split='test'").fetchall()
    test_ids = {'quickdraw_' + key for key, _ in test}
    test_rasters = {digest for _, digest in test}
    reports = {}
    pilot = ROOT/'data/quickdraw_followup'
    for split in ('train', 'val', 'test'):
        rows = (json.loads(line) for line in (pilot/f'{split}.jsonl').read_text().splitlines())
        sources = {row['id']: row['clean'] for row in rows}
        raster_digests = set()
        for path in sources.values():
            with Image.open(pilot/path) as image:
                raster_digests.add(hashlib.sha256(image.convert('L').tobytes()).hexdigest())
        overlap = len(test_ids.intersection(sources)), len(test_rasters.intersection(raster_digests))
        if any(overlap):
            raise ValueError(f'Previous ViT pilot source overlaps held-out full-cohort test in {split}')
        reports[split] = dict(pilot_sources=len(sources), overlap_ids=overlap[0], overlap_rasters=overlap[1])
    return dict(previous_run='runs/sketch_followup/repair', test_sources=len(test), results=reports,
                raster_comparison='SHA-256 of clean 512-pixel grayscale byte arrays')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=ROOT/'data/quickdraw_80_10_10/sketches.sqlite3')
    p.add_argument('--out', type=Path, default=ROOT/'runs/llava_test_comparison')
    p.add_argument('--per-cell', type=int, default=1,
                   help='Hash-ranked panel sources per category/variant, from 1 to 40')
    args = p.parse_args()
    if not 1 <= args.per_cell <= 40:
        p.error('--per-cell must be between 1 and 40')
    seed, size = 342, 256
    data = OneView(args.db, 'test', size, seed)
    rows, cells = [], {}
    for idx, variant in enumerate(data.variant_offsets):
        meta = data.base.metadata(idx * len(data.variants) + variant)
        key = meta['id']
        # Selection and generator noise have separate hash namespaces.
        noise_bytes = hashlib.sha256(f'test-noise-v1/{seed}/{key}'.encode()).digest()
        row = dict(meta, case_id=key, dataset='quickdraw', target=None, variant_index=variant,
                   generation_seed=int.from_bytes(noise_bytes[:4], 'big') & 0x7fffffff)
        rows.append(row)
        rank = hashlib.sha256(f'test-panel-v1/{seed}/{key}'.encode()).digest()
        cell = (row['category'], variant)
        cells.setdefault(cell, []).append((rank, row))
    counts = Counter((r['category'], r['variant_index']) for r in rows)
    if (len(rows) != 10400 or len({r['id'] for r in rows}) != 10400 or
            len(counts) != 260 or set(counts.values()) != {40}):
        raise ValueError('Expected 10,400 distinct test sources, 40 in each category/variant cell')
    selected = (row for entries in cells.values()
                for _, row in sorted(entries, key=lambda entry: entry[0])[:args.per_cell])
    panel = sorted(selected, key=lambda row: row['source_index'])
    if len({row['generation_seed'] for row in panel}) != len(panel):
        raise ValueError('Generation seed collision within panel')
    # Check every test ID and stored clean-raster digest against other splits.
    with closing(open_db(args.db)) as con:
        for col in ('key_id', 'raster_sha256'):
            duplicates, = con.execute(f"""SELECT COUNT(*) FROM
                (SELECT {col} FROM sketches WHERE split='test' INTERSECT
                 SELECT {col} FROM sketches WHERE split IN ('train','val'))""").fetchone()
            if duplicates:
                raise ValueError(f'Source leakage in {col}')
    args.out.mkdir(parents=True, exist_ok=True)
    full = args.out/'test_cases.jsonl'
    suffix = '' if args.per_cell == 1 else f'_{len(panel)}'
    subset = args.out/f'panel{suffix}.jsonl'
    write_fixed(full, encoded_rows(rows))
    write_fixed(subset, encoded_rows(panel))
    summary = dict(seed=seed, size=size, split='test', test_sources=len(rows), generation_sources=len(panel),
                   categories=len(data.categories), variants=list(data.variants), per_full_cell=40,
                   per_generation_cell=args.per_cell, test_overlap_with_train_validation_ids_and_rasters=0,
                   db_sha256=file_sha256(args.db), test_cases_sha256=file_sha256(full),
                   panel_sha256=file_sha256(subset),
                   selection=('Smallest SHA256(test-panel-v1/342/source_id) in each category and variant cell'
                              if args.per_cell == 1 else
                              f'First {args.per_cell} SHA256(test-panel-v1/342/source_id) ranks per category and variant'),
                   generation_seed='Low 31 bits of big-endian first 4 SHA256(test-noise-v1/342/source_id) bytes')
    write_fixed(args.out/f'test_cohort{suffix}.json', json.dumps(summary, sort_keys=True, indent=2) + '\n')
    isolation = verify_pilot_isolation(args.db)
    write_fixed(args.out/'prior_run_overlap.json', json.dumps(isolation, sort_keys=True, indent=2) + '\n')
    print(f'Verified {len(rows)} test cases, {len(panel)} generation panel cases at {args.out}.')


if __name__ == '__main__':
    main()
