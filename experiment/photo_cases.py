"""Read matched three-arm COCO generations and their aligned source photos."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ('raw', 'proposed', 'published')


def manifest(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def photo_triplets(root, excluded, *, case_manifest=None, folders=None, data=None):
    """Yield one validated triplet per photo, corruption and generation seed."""
    cases = manifest(case_manifest or root / 'runs/cases.jsonl')
    if folders is None:
        folders = [root / 'runs' / run for run in ('generation', 'generation_repeat')]
    data = data or root / 'data/sketch_repair_v1'
    for folder in folders:
        for case in cases:
            if case['dataset'] != 'coco2017' or not case['target']:
                continue
            images, specs, flags = [], [], []
            for method in METHODS:
                image = folder / method / (case['case_id'] + '.png')
                meta = json.loads(image.with_suffix('.json').read_text())
                spec = meta['settings']
                if hashlib.sha256(image.read_bytes()).hexdigest() != meta['png_sha256']:
                    raise ValueError(f'Image hash mismatch for {image}')
                if (spec['case_id'], spec['arm'], spec['prompt']) != (case['case_id'], method, case['prompt']):
                    raise ValueError(f'Unexpected render metadata for {image}')
                images.append(image)
                specs.append({k: v for k, v in spec.items() if k not in ('arm', 'condition_sha256')})
                flags.append(meta['safety_flag'])
            if any(spec != specs[0] for spec in specs[1:]):
                raise ValueError(f"Unmatched arms for {case['case_id']}")
            if any(flags):
                excluded.append({'case_id': case['case_id'], 'run': folder.name})
                continue
            yield ('generated_photo', case, specs[0]['seed'], data / case['target'], images)


def save_csv(path, rows):
    if not rows:
        raise ValueError(f'No paired observations for {path}')
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summaries(rows, metric="lpips"):
    """Average within source and return paired source-bootstrap intervals."""
    result = []
    rng = np.random.default_rng(342)
    for scope in sorted({r['scope'] for r in rows}):
        current = [r for r in rows if r['scope'] == scope]
        by_source = defaultdict(list)
        for r in current:
            by_source[r['source_id'],r['method']].append(r[metric])
        ids = sorted({r['source_id'] for r in current})
        by_method = {m: np.array([np.mean(by_source[i,m]) for i in ids]) for m in METHODS}
        indices = rng.integers(len(ids), size=(10000,len(ids)))
        values = dict(by_method)
        for comparison in ('raw', 'published'):
            values['proposed_minus_' + comparison] = by_method['proposed'] - by_method[comparison]
        for label, a in values.items():
            low, high = np.quantile(a[indices].mean(axis=1), [.025, .975])
            result.append(dict(scope=scope, statistic=label, sources=len(ids),
                               matched_triplets=len(current)//len(METHODS),
                               mean=float(a.mean()), ci_low=float(low), ci_high=float(high)))
    return result
