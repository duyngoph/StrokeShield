"""Prepare or verify a category-balanced 80/10/10 split of the existing QuickDraw cohort."""
import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SEED = 342
SPLITS = ('train', 'val', 'test')
ORIGINAL_PER_CATEGORY = (5000, 100, 100)
NEW_PER_CATEGORY = (4160, 520, 520)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def assigned_rows(db):
    groups = defaultdict(lambda: defaultdict(list))
    for split, key, category in db.execute(
        'SELECT split,key_id,category FROM original.sketches ORDER BY split,idx'
    ):
        groups[category][split].append(key)
    if len(groups) != 20:
        raise ValueError('Expected 20 source categories')
    for column, (category, group) in enumerate(sorted(groups.items())):
        if set(group) != set(SPLITS) or tuple(len(group[s]) for s in SPLITS) != ORIGINAL_PER_CATEGORY:
            raise ValueError(f'Unexpected source counts for {category}')
        # Keep original validation and test IDs first, in their existing order.
        ranked = sorted(group['train'], key=lambda key: hashlib.sha256(
            f'{SEED}/{category}/{key}'.encode('utf-8')).digest())
        val_extra = NEW_PER_CATEGORY[1] - len(group['val'])
        extra = val_extra + NEW_PER_CATEGORY[2] - len(group['test'])
        by_split = (ranked[extra:], group['val'] + ranked[:val_extra],
                    group['test'] + ranked[val_extra:extra])
        for split, keys in zip(SPLITS, by_split):
            for rank, key in enumerate(keys):
                yield split, rank * len(groups) + column, key


def verify(db):
    if db.execute('PRAGMA main.integrity_check').fetchone() != ('ok',):
        raise ValueError('SQLite integrity check failed')
    matches, unique_ids, unique_rasters = db.execute("""
        SELECT count(*), count(DISTINCT n.key_id), count(DISTINCT n.raster_sha256)
        FROM main.sketches n JOIN original.sketches o USING (key_id)
        WHERE n.category = o.category AND n.drawing = o.drawing
              AND n.raster_sha256 = o.raster_sha256
    """).fetchone()
    old_count = db.execute('SELECT count(*) FROM original.sketches').fetchone()[0]
    new_count = db.execute('SELECT count(*) FROM main.sketches').fetchone()[0]
    if not (matches == unique_ids == unique_rasters == old_count == new_count == 104000):
        raise ValueError('Source IDs, rasters, or stroke records do not match the original cohort')
    moved_holdouts = db.execute("""
        SELECT count(*) FROM main.sketches n JOIN original.sketches o USING (key_id)
        WHERE o.split IN ('val','test') AND (n.split != o.split OR n.idx != o.idx)
    """).fetchone()[0]
    if moved_holdouts:
        raise ValueError('Original holdout IDs or indices changed')
    counts = {}
    for split, expected in zip(SPLITS, NEW_PER_CATEGORY):
        counts_by_category = dict(db.execute(
            'SELECT category,count(*) FROM main.sketches WHERE split=? GROUP BY category', (split,)))
        if len(counts_by_category) != 20 or set(counts_by_category.values()) != {expected}:
            raise ValueError(f'Unbalanced {split} counts')
        counts[split] = sum(counts_by_category.values())
        bounds = db.execute('SELECT min(idx),max(idx) FROM main.sketches WHERE split=?', (split,)).fetchone()
        if bounds != (0, counts[split] - 1):
            raise ValueError(f'Noncontiguous {split} indices')
    return counts


def build(source, out, fingerprint):
    db_file = out / 'sketches.sqlite3'
    with closing(sqlite3.connect(db_file.as_uri(), uri=True)) as db:
        db.execute('ATTACH DATABASE ? AS original', (source.as_uri() + '?mode=ro',))
        with db:
            db.execute("""CREATE TABLE sketches (
                split TEXT NOT NULL, idx INTEGER NOT NULL, key_id TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL, drawing TEXT NOT NULL, raster_sha256 TEXT NOT NULL UNIQUE,
                PRIMARY KEY(split,idx)) WITHOUT ROWID""")
            db.executemany("""
                INSERT INTO sketches
                SELECT ?,?,key_id,category,drawing,raster_sha256 FROM original.sketches WHERE key_id=?
            """, assigned_rows(db))
        counts = verify(db)
    summary = dict(seed=SEED, source_sqlite_sha256=fingerprint,
                   sqlite_sha256=sha256(db_file), counts=counts, total_unique_drawings=sum(counts.values()),
                   per_category_per_split=dict(zip(SPLITS, NEW_PER_CATEGORY)),
                   categories=20, retained_original_val=2000, retained_original_test=2000,
                   verified=['sqlite_integrity', 'identical_source_ids_strokes_and_raster_hashes',
                             'globally_unique_ids_and_raster_hashes', 'unchanged_original_holdout_ids_and_indices',
                             'balanced_categories', 'contiguous_indices'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return counts


def prepare(source, out):
    db_file = out / 'sketches.sqlite3'
    fingerprint = sha256(source)
    summary_path = out / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary_path.exists() and (summary.get('source_sqlite_sha256'), summary.get('seed')) != (fingerprint, SEED):
        raise ValueError('Existing summary refers to another split. Choose a new --out directory.')
    if db_file.exists():
        if summary.get('sqlite_sha256') != sha256(db_file):
            raise ValueError('Existing database has no matching summary. Choose a new --out directory.')
        with closing(sqlite3.connect(db_file.as_uri() + '?mode=ro', uri=True)) as db:
            db.execute('ATTACH DATABASE ? AS original', (source.as_uri() + '?mode=ro',))
            counts = verify(db)
            if counts != summary.get('counts'):
                raise ValueError('Summary counts differ from the database')
    else:
        with TemporaryDirectory(dir=out) as temp:
            stage = Path(temp)
            counts = build(source, stage, fingerprint)
            # Publish the complete database last. An interrupted build with only a
            # matching summary is safe to rebuild on the next invocation.
            (stage / 'summary.json').replace(summary_path)
            (stage / 'sketches.sqlite3').replace(db_file)
    print(f'Verified {db_file} with source counts {counts}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/quickdraw_100k/sketches.sqlite3')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/quickdraw_80_10_10')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if source == out / 'sketches.sqlite3':
        parser.error('Choose a different destination for the new split')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.resplit.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(source, out)


if __name__ == '__main__':
    main()
