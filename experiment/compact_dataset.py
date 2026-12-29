"""Read vector sketches from SQLite and produce repair inputs on demand."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from contextlib import closing

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.prepare_sketch_data import corrupt, stable_seed
from experiment.quickdraw_raster import render_sketch

TRAIN_VARIANTS = (('identity', 0), ('erase', None), ('extra', None), ('mixed', None))
EVAL_VARIANTS = (('identity', 0),) + tuple(
    (kind, severity) for kind in ('erase', 'extra', 'mixed', 'warp') for severity in (1, 2, 3))


def open_db(path):
    path = Path(path).resolve()
    return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)


def prompt_for(category):
    article = 'an' if category[:1].lower() in 'aeiou' else 'a'
    return f'a photo of {article} {category}'


class CompactSketchDataset(Dataset):
    """Returns binary uint8 [1,H,W] tensors and provenance, with no generated PNG cache."""

    @staticmethod
    def source_count(db, split):
        with closing(open_db(db)) as conn:
            return conn.execute('SELECT count(*) FROM sketches WHERE split=?', (split,)).fetchone()[0]

    def __init__(self, db, split='train', seed=342, size=512, source_indices=None,
                 variants=None, include_changed=True, crop=0):
        if split not in ('train', 'val', 'test'):
            raise ValueError(f'Unknown split {split!r}')
        if size < 64 or not 0 <= crop <= size:
            raise ValueError('Expected size >=64 and 0 <= crop <= size')
        self.db = Path(db).resolve()
        self.split, self.seed, self.size = split, seed, size
        self.crop = crop
        self.include_changed = include_changed
        with closing(open_db(self.db)) as conn:
            n, lo, hi = conn.execute('SELECT count(*),min(idx),max(idx) FROM sketches WHERE split=?',
                                     (split,)).fetchone()
            if n == 0 or lo != 0 or hi != n - 1:
                raise ValueError(f'{split}: expected contiguous zero-based sketch indices')
            self.prompts = [prompt_for(r[0]) for r in conn.execute(
                'SELECT DISTINCT category FROM sketches WHERE split=? ORDER BY category', (split,))]
        self.source_indices = range(n) if source_indices is None else tuple(source_indices)
        if source_indices is not None and (any(i < 0 or i >= n for i in self.source_indices)
                                            or len(set(self.source_indices)) != len(self.source_indices)):
            raise ValueError('Expected distinct in-range source indices')
        default = TRAIN_VARIANTS if split == 'train' else EVAL_VARIANTS
        self.variants = default if variants is None else tuple(variants)
        allowed = set(EVAL_VARIANTS) | (set(TRAIN_VARIANTS) if split == 'train' else set())
        if not self.variants or any(v not in allowed for v in self.variants):
            raise ValueError('Invalid corruption/severity combination')
        if split == 'train' and any(kind == 'warp' for kind, _ in self.variants):
            raise ValueError('Warp is held out from training')
        self.epoch = torch.zeros(1, dtype=torch.int64).share_memory_()
        self._connection = None
        self._pid = None

    def set_epoch(self, epoch):
        """Call before starting each epoch; worker processes share this scalar."""
        if epoch < 0:
            raise ValueError('Epoch must be nonnegative')
        if self.split == 'train':
            self.epoch[0] = epoch

    def __len__(self):
        return len(self.source_indices) * len(self.variants)

    def __getstate__(self):
        # A spawned worker must open its own SQLite handle.
        return dict(self.__dict__, _connection=None, _pid=None)

    def _conn(self):
        if self._pid != os.getpid():
            if self._connection is not None:
                self._connection.close()
            self._connection = open_db(self.db)
            self._pid = os.getpid()
            cv2.setNumThreads(1)
        return self._connection

    def _source(self, index, drawing):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source_pos, variant = divmod(index, len(self.variants))
        idx = self.source_indices[source_pos]
        kind, severity = self.variants[variant]
        columns = 'key_id,category,drawing' if drawing else 'key_id,category'
        row = self._conn().execute(
            f'SELECT {columns} FROM sketches WHERE split=? AND idx=?', (self.split, idx)).fetchone()
        ident = 'quickdraw_' + str(row[0])
        epoch = int(self.epoch[0]) if self.split == 'train' else 0
        damage_seed = stable_seed(f'{self.split}/{ident}/{kind}/{severity}/{epoch}', self.seed)
        if severity is None:
            severity = 1 + damage_seed % 3
        meta = dict(id=ident, category=row[1], prompt=prompt_for(row[1]), split=self.split,
                    corruption=kind, severity=severity, source_index=idx,
                    corruption_seed_hex=f'{damage_seed:016x}')
        return meta, damage_seed, row[2] if drawing else None

    def metadata(self, index):
        """Read row identifiers and damage parameters without loading stroke vectors."""
        return self._source(index, False)[0]

    def __getitem__(self, index):
        meta, seed, drawing = self._source(index, True)
        clean = render_sketch(json.loads(drawing), self.size)
        damaged, _ = corrupt(clean, meta['corruption'], meta['severity'], seed)
        if 0 < self.crop < self.size:
            rng = np.random.default_rng(stable_seed('crop', seed))
            max_pos = self.size - self.crop
            y, x = rng.integers(max_pos + 1, size=2)
            if meta['corruption'] != 'identity' and rng.random() < 0.25:
                changed = np.argwhere(clean != damaged)
                if len(changed):
                    y, x = np.clip(changed[rng.integers(len(changed))] - self.crop // 2, 0, max_pos)
            clean = clean[y:y+self.crop, x:x+self.crop]
            damaged = damaged[y:y+self.crop, x:x+self.crop]
        item = dict(meta, input=torch.from_numpy(np.ascontiguousarray(damaged))[None],
                    target=torch.from_numpy(np.ascontiguousarray(clean))[None])
        if self.include_changed:
            item['changed_label'] = (item['input'] != item['target']).to(torch.uint8) * 255
        return item


def main():
    p = argparse.ArgumentParser(description='Benchmark the compact vector-to-repair-data loader.')
    p.add_argument('--db', type=Path, default=PROJECT / 'data/quickdraw_100k/sketches.sqlite3')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--batches', type=int, default=100)
    p.add_argument('--crop', type=int, default=256)
    args = p.parse_args()
    torch.set_num_threads(2)
    train = CompactSketchDataset(args.db, crop=args.crop, include_changed=False)
    rng = torch.Generator().manual_seed(342)
    loader = DataLoader(train, batch_size=args.batch, num_workers=args.workers,
                        shuffle=True, generator=rng)
    start = time.monotonic()
    examples = 0
    first = None
    for i, batch in enumerate(loader):
        if i == 0:
            first = dict(batch_shape=list(batch['input'].shape), example_prompt=batch['prompt'][0])
        examples += batch['input'].shape[0]
        if i + 1 >= args.batches:
            break
    elapsed = time.monotonic()-start
    print(json.dumps(dict(db=str(args.db), train_sources=len(train.source_indices),
                          examples_per_epoch=len(train), measured_examples=examples, seconds=elapsed,
                          examples_per_second=examples/elapsed, workers=args.workers, **first), indent=2))


if __name__ == '__main__':
    main()
