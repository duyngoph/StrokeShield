"""Build a reproducible 100k-training-drawing QuickDraw SQLite dataset."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import tempfile
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image

from quickdraw_raster import render_sketch


ROOT = Path(__file__).resolve().parents[1]
SEED = 1298342
CATEGORIES = ('airplane', 'apple', 'backpack', 'bicycle', 'bird', 'bus', 'butterfly',
              'camera', 'car', 'cat', 'chair', 'dog', 'fish', 'flower', 'guitar',
              'house', 'sailboat', 'shoe', 'tree', 'umbrella')
PER_CATEGORY = {'train': 5000, 'val': 100, 'test': 100}
RESERVOIR = 5800
SOURCE = 'https://storage.googleapis.com/quickdraw_dataset/full/simplified/'


def compact(value):
    return json.dumps(value, separators=(',', ':'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def acquire(task):
    category, cache = task
    path = cache / f'{category}.jsonl.gz'
    archive_info = cache / f'{category}.json'
    url = SOURCE + category + '.ndjson'
    if path.exists() and archive_info.exists():
        cached = json.loads(archive_info.read_text())
        if cached['reservoir_sha256'] == file_sha(path) and cached['seed'] == SEED:
            return cached
    # Uniform reservoir over every eligible record in the category, including
    # the tail of the source file. Store only the retained draw IDs and vectors.
    for attempt in range(4):
        try:
            rng = random.Random(f'{SEED}/reservoir/{category}')
            reservoir, total, eligible, byte_count = [], 0, 0, 0
            digest = hashlib.sha256()
            md5 = hashlib.md5()
            with urllib.request.urlopen(url, timeout=90) as response:
                expected_md5 = next(k.split('=', 1)[1] for k in
                    ','.join(response.headers.get_all('x-goog-hash')).replace(' ', '').split(',')
                    if k.startswith('md5='))
                generation = response.headers['x-goog-generation']
                size = int(response.headers['Content-Length'])
                # Spool a category transiently to decouple network and parsing.
                with tempfile.TemporaryFile() as raw:
                    for block in iter(lambda: response.read(1 << 20), b''):
                        raw.write(block)
                        digest.update(block)
                        md5.update(block)
                        byte_count += len(block)
                    if byte_count != size or base64.b64encode(md5.digest()).decode() != expected_md5:
                        raise OSError(f'Incomplete or corrupt upstream file for {category}')
                    raw.seek(0)
                    for line in raw:
                        record = json.loads(line)
                        total += 1
                        if not record['recognized'] or len(record['drawing']) < 2:
                            continue
                        eligible += 1
                        slot = eligible - 1 if eligible <= RESERVOIR else rng.randrange(eligible)
                        if slot >= RESERVOIR:
                            continue
                        item = [str(record['key_id']), record['drawing']]
                        if slot == len(reservoir):
                            reservoir.append(item)
                        else:
                            reservoir[slot] = item
            if len(reservoir) != RESERVOIR:
                raise ValueError(f'Too few eligible drawings for {category}')
            temporary = path.with_suffix('.part')
            with temporary.open('wb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0) as gz:
                for entry in reservoir:
                    gz.write((compact(entry) + '\n').encode('utf8'))
            temporary.replace(path)
            info = dict(category=category, url=url, cloud_generation=generation, bytes=byte_count,
                        source_sha256=digest.hexdigest(), verified_md5_base64=expected_md5,
                        recognized_multistroke=eligible, source_lines=total,
                        candidate_drawings=len(reservoir), seed=SEED,
                        reservoir_sha256=file_sha(path))
            archive_info.write_text(json.dumps(info, indent=2) + '\n')
            print(f'Fetched and sampled {category}: {eligible:,}/{total:,} eligible', flush=True)
            return info
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def exclusions():
    ids, hashes, previous = set(), set(), {}
    for folder, splits in (('sketch_repair_v1', ('external_test',)),
                           ('quickdraw_followup', ('train', 'val', 'test'))):
        base = ROOT / 'data' / folder
        seen = set()
        for split in splits:
            with (base / f'{split}.jsonl').open() as f:
                for line in f:
                    row = json.loads(line)
                    key = row['id'].removeprefix('quickdraw_')
                    if key in seen:
                        continue
                    seen.add(key)
                    with Image.open(base / row['clean']) as im:
                        hashes.add(sha(np.asarray(im.convert('L')).tobytes()))
        ids.update(seen)
        previous[folder] = len(seen)
    # Also exclude unused members of the previous follow-up candidate pool.
    for f in sorted((ROOT / 'data/raw/quickdraw_followup').glob('*.jsonl')):
        for row in map(json.loads, f.open()):
            ids.add(str(row['key_id']))
            hashes.add(sha(render_sketch(row['drawing']).tobytes()))
    return ids, hashes, previous


def verify(connection, excluded_ids, excluded_hashes, full_replay):
    if connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
        raise RuntimeError('SQLite integrity check failed')
    seen_ids, seen_hashes, counts = set(), set(), Counter()
    for split, idx, key, category, drawing, digest in connection.execute(
        'SELECT split,idx,key_id,category,drawing,raster_sha256 FROM sketches ORDER BY split,idx'
    ):
        if (key in excluded_ids or key in seen_ids or digest in excluded_hashes or digest in seen_hashes):
            raise ValueError(f'Duplicate source ID/raster or overlap with prior experiments: {key}')
        if category not in CATEGORIES or split not in PER_CATEGORY:
            raise ValueError(f'Unknown group {category}/{split}')
        expected_idx = counts[split,category] * len(CATEGORIES) + CATEGORIES.index(category)
        if idx != expected_idx:
            raise ValueError(f'Unexpected split index {split}/{idx}')
        if full_replay and sha(render_sketch(json.loads(drawing)).tobytes()) != digest:
            raise ValueError(f'Raster checksum failed: {key}')
        seen_ids.add(key)
        seen_hashes.add(digest)
        counts[split, category] += 1
    for split, expected in PER_CATEGORY.items():
        if any(counts[split, category] != expected for category in CATEGORIES):
            raise ValueError(f'Split count verification failed for {split}')
    return len(seen_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'data/quickdraw_100k')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.build.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args)


def prepare(args):
    cache = args.out/'source_reservoirs'
    cache.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    db = args.out/'sketches.sqlite3'
    if args.verify_only:
        previous_ids, previous_hashes, _ = exclusions()
        with sqlite3.connect(f'{db.resolve().as_uri()}?mode=ro', uri=True) as connection:
            count = verify(connection, previous_ids, previous_hashes, True)
        print(f'All {count:,} raster SHA-256 values, unique IDs, counts, indices and historical exclusions verified.')
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        provenance = list(pool.map(acquire, [(category, cache) for category in CATEGORIES]))
    previous_ids, previous_hashes, previous = exclusions()
    reserved_ids = previous_ids.copy()
    reserved_hashes = previous_hashes.copy()
    temporary = args.out/f'sketches.{os.getpid()}.sqlite3.part'
    skipped, rows_written = Counter(), 0
    try:
        with sqlite3.connect(temporary) as connection:
            connection.execute('''CREATE TABLE sketches (
                split TEXT NOT NULL, idx INTEGER NOT NULL, key_id TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL, drawing TEXT NOT NULL, raster_sha256 TEXT NOT NULL UNIQUE,
                PRIMARY KEY(split,idx)) WITHOUT ROWID''')
            for category_idx, category in enumerate(CATEGORIES):
                with gzip.open(cache/f'{category}.jsonl.gz', 'rt') as f:
                    candidates = [json.loads(line) for line in f]
                random.Random(f'{SEED}/split/{category}').shuffle(candidates)
                candidates = iter(candidates)
                for split, count in PER_CATEGORY.items():
                    rows = []
                    for i in range(count):
                        for key, drawing in candidates:
                            if key in reserved_ids:
                                skipped['source_id'] += 1
                                continue
                            digest = sha(render_sketch(drawing).tobytes())
                            if digest in reserved_hashes:
                                skipped['raster_sha256'] += 1
                                continue
                            break
                        else:
                            raise ValueError(f'Candidate pool exhausted for {category}')
                        reserved_ids.add(key)
                        reserved_hashes.add(digest)
                        rows.append((split, i*len(CATEGORIES)+category_idx, key, category, compact(drawing), digest))
                    connection.executemany('INSERT INTO sketches VALUES (?,?,?,?,?,?)', rows)
                    rows_written += len(rows)
                print(f'{rows_written:,} drawings indexed', flush=True)
            connection.commit()
            verify(connection, previous_ids, previous_hashes, True)
        temporary.replace(db)
    finally:
        temporary.unlink(missing_ok=True)
    summary = dict(source='Google Quick, Draw! simplified vector drawings',
                   source_repository='https://github.com/googlecreativelab/quickdraw-dataset',
                   license='CC BY 4.0', source_objects=provenance, categories=CATEGORIES,
                   seed=SEED, counts={s:n*len(CATEGORIES) for s,n in PER_CATEGORY.items()},
                   per_category_per_split=PER_CATEGORY, total_unique_drawings=rows_written,
                   prior_unique_ids_excluded=len(previous_ids), prior_unique_rasters_excluded=len(previous_hashes),
                   prior_manifest_source_counts=previous, candidate_rejections=dict(skipped),
                   sqlite_sha256=file_sha(db), sqlite_bytes=db.stat().st_size,
                   verified=['sqlite_integrity', 'all_rasters_rerendered_sha256', 'unique_key_id',
                             'unique_raster_sha256', 'prior_id_and_raster_exclusion',
                             'balanced_categories', 'contiguous_indices'])
    path = args.out/'summary.json'
    new_summary = path.with_suffix('.json.part')
    new_summary.write_text(json.dumps(summary, indent=2)+'\n')
    new_summary.replace(path)
    print(f'Built {db} with {rows_written:,} verified drawings.', flush=True)


if __name__ == '__main__':
    main()
