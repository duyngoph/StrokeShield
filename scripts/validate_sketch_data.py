#!/usr/bin/env python3
"""Check split isolation, data integrity, masks, and reproducible corruptions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_sketch_data import corrupt


def read(path):
    with Image.open(path) as im:
        return np.array(im)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    root = args.root
    config = json.loads((root / 'config.json').read_text())
    expected = json.loads((root / 'summary.json').read_text())
    assert {p.stem for p in root.glob('*.jsonl')} == set(expected), 'Missing or extra split manifests'
    ids, clean_hashes, report = {}, {}, {}
    for manifest in sorted(root.glob('*.jsonl')):
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        split = manifest.stem
        assert len(rows) == expected[split], f'Incomplete manifest: {split}'
        ids[split] = {r['id'] for r in rows}
        clean_cache = {}
        for row in rows:
            assert row['split'] == split
            if row['id'] not in clean_cache:
                clean_cache[row['id']] = read(root / row['clean'])
                if row['target']:
                    target = read(root / row['target'])
                    assert target.shape == (config['size'], config['size'], 3)
            clean = clean_cache[row['id']]
            source = read(root / row['source'])
            changed = read(root / row['changed_mask'])
            assert source.shape == clean.shape == changed.shape == (config['size'], config['size'])
            assert set(np.unique(clean)) <= {0, 255}
            assert set(np.unique(source)) <= {0, 255}
            assert np.array_equal(changed, (source != clean).astype('uint8') * 255)
            if row['corruption'] == 'identity':
                assert np.array_equal(source, clean)
            if split == 'train':
                assert row['corruption'] != 'warp'
                assert row['original_split'] == 'train2017'
            if split == 'test':
                assert row['original_split'] == 'val2017'
            if row['hole_mask']:
                holes = read(root / row['hole_mask'])
                assert row['corruption'] == 'erase'
                assert np.array_equal(source[holes == 0], clean[holes == 0])
                assert not source[holes > 0].any()
        # Reproduce one example of each corruption and severity.
        checked = set()
        for row in rows:
            key = (row['corruption'], row['severity'])
            if key not in checked:
                predicted, _ = corrupt(clean_cache[row['id']], *key, row['corruption_seed'])
                assert np.array_equal(predicted, read(root / row['source']))
                checked.add(key)
        clean_hashes[split] = {hashlib.sha256(a.tobytes()).hexdigest() for a in clean_cache.values()}
        report[split] = dict(source_images=len(ids[split]), examples=len(rows),
                             corruptions=dict(Counter(r['corruption'] for r in rows)))
    for a in ids:
        for b in ids:
            if a < b:
                assert not ids[a] & ids[b], f'Source ID leakage: {a}, {b}'
                assert not clean_hashes[a] & clean_hashes[b], f'Identical conditions: {a}, {b}'
    report['checks_passed'] = ['all_images_readable', 'source_id_split_isolation',
                               'no_identical_conditions_across_splits', 'exact_changed_masks',
                               'known_hole_masks', 'held_out_warp', 'reproducible_corruptions']
    (root / 'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
