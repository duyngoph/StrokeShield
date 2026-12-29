"""Score generated COCO photos against real photos with clean-mode FID and KID.

Install clean-fid==0.1.35. The first run downloads the canonical Inception
weights from NVLabs into the project. Run from experiment/ or the project root.
"""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid
from cleanfid.inception_torchscript import InceptionV3W

from photo_cases import METHODS, ROOT, manifest, photo_triplets, save_csv

INCEPTION = 'inception-2015-12-05.pt'
WEIGHT_HASH = 'f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4'
WEIGHT_URL = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/' + INCEPTION


def empirical_fid(real, generated):
    """Use the sample-space form of the FID covariance trace for small sets."""
    if max(len(real), len(generated)) >= real.shape[1]:
        return float(fid.fid_from_feats(real, generated))
    mean_real, mean_gen = real.mean(axis=0), generated.mean(axis=0)
    x = (real - mean_real) / np.sqrt(len(real) - 1)
    y = (generated - mean_gen) / np.sqrt(len(generated) - 1)
    # The singular values of X Y^T sum to Tr[(C_real^0.5 C_gen C_real^0.5)^0.5].
    trace = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    distance = ((mean_real - mean_gen)**2).sum() + (x*x).sum() + (y*y).sum() - 2*trace
    return max(float(distance), 0.)


def disjoint_references(data, cases_path, reference_manifest):
    """Remove all generated-case sources from the held-out COCO photo pool."""
    pool = {}
    for row in manifest(reference_manifest):
        if row['dataset'] != 'coco2017':
            continue
        source = row['id']
        if row['split'] != 'test' or source != f"coco_{row['coco_image_id']:012d}":
            raise ValueError(f'Invalid held-out COCO reference {source}')
        path = data / row['target']
        if pool.setdefault(source, path) != path:
            raise ValueError(f'Inconsistent photo paths for {source}')
    if len(set(pool.values())) != len(pool):
        raise ValueError('Multiple COCO IDs point to the same reference photo')
    for split in ('train', 'val'):
        used = {r['id'] for r in manifest(data / (split + '.jsonl')) if r['dataset'] == 'coco2017'}
        if pool.keys() & used:
            raise ValueError(f'COCO test references overlap project {split} sources')
    generated_ids = {r['id'] for r in manifest(cases_path) if r['dataset'] == 'coco2017'}
    if not generated_ids <= pool.keys():
        raise ValueError('Expected all generation sources in the input COCO test manifest')
    remaining = sorted(pool.keys() - generated_ids)
    if len(remaining) < 2:
        raise ValueError('Too few disjoint reference photos')
    return [pool[i] for i in remaining], dict(
        project_test_sources=len(pool), reference_sources=remaining, removed_generated_sources=sorted(generated_ids),
        overlap_with_scored_generations=0, overlap_with_project_train=0, overlap_with_project_val=0,
        manifest=str(reference_manifest), split='test',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=ROOT/'runs/cases.jsonl')
    parser.add_argument('--data', type=Path, default=ROOT/'data/sketch_repair_v1')
    parser.add_argument('--reference-manifest', type=Path,
                        help='Use unused photos from this project COCO test manifest as disjoint references')
    parser.add_argument('--generation', type=Path, nargs='+',
                        default=[ROOT/'runs/generation', ROOT/'runs/generation_repeat'])
    parser.add_argument('--out', type=Path, default=ROOT/'runs/photo_metrics')
    parser.add_argument('--weights', type=Path, default=ROOT/'runs/weights/clean_fid')
    parser.add_argument('--device', default='cpu', choices=['cpu','cuda'])
    parser.add_argument('--batch-size', default=12, type=int)
    args = parser.parse_args()
    if len({folder.name for folder in args.generation}) != len(args.generation):
        parser.error('Each generation directory must have a distinct name')

    excluded, runs = [], {}
    for folder in args.generation:
        records = {}
        for _, case, seed, ref, outputs in photo_triplets(
                ROOT, excluded, case_manifest=args.cases, folders=[folder], data=args.data):
            if case['id'] in records:
                raise ValueError(f"Multiple cases for source {case['id']}. Select one per source per run.")
            records[case['id']] = (case['case_id'], seed, ref, outputs)
        runs[folder.name] = records
    ids = sorted(set.intersection(*(set(records) for records in runs.values())))
    if len(ids) < 2:
        raise ValueError('FID and KID require at least two common source photos')

    args.weights.mkdir(parents=True, exist_ok=True)
    weights = args.weights/INCEPTION
    if not weights.is_file():
        torch.hub.download_url_to_file(WEIGHT_URL, str(weights), hash_prefix=WEIGHT_HASH)
    with weights.open('rb') as file:
        if hashlib.file_digest(file, 'sha256').hexdigest() != WEIGHT_HASH:
            raise ValueError(f'Unexpected Inception weights in {weights}')

    torch.set_num_threads(4)
    model = InceptionV3W(str(args.weights), download=False).to(args.device).eval()

    def features(paths):
        feats = fid.get_files_features([str(p) for p in paths], model=model, mode='clean',
                                       device=args.device, batch_size=args.batch_size,
                                       num_workers=0, verbose=False)
        if feats.shape != (len(paths), 2048) or not np.isfinite(feats).all():
            raise ValueError('Invalid Inception features')
        return feats.astype(np.float64)

    first = next(iter(runs.values()))
    matched_paths = [first[i][2] for i in ids]
    reference_paths = matched_paths
    reference_details = dict(reference_sources=ids, overlap_with_scored_generations=len(ids))
    prefix = 'distribution'
    if args.reference_manifest:
        reference_paths, reference_details = disjoint_references(args.data, args.cases, args.reference_manifest)
        prefix = 'distribution_disjoint'
    real = features(reference_paths)
    subset_size = min(len(ids), len(real), 1000)
    subsets = 1 if subset_size == len(ids) == len(real) else 100
    rows = []
    for run, records in runs.items():
        if [records[i][2] for i in ids] != matched_paths:
            raise ValueError(f'Reference mismatch for {run}')
        for index, arm in enumerate(METHODS):
            generated = features([records[i][3][index] for i in ids])
            np.random.seed(342)  # Same KID subsamples across arms and runs.
            kid = fid.kernel_distance(real, generated, num_subsets=subsets, max_subset_size=subset_size)
            rows.append(dict(run=run, method=arm, sources=len(ids), reference_photos=len(real),
                             fid=empirical_fid(real, generated),
                             kid=kid, kid_x1000=kid*1000))
            print(rows[-1], flush=True)
    summary = []
    for arm in METHODS:
        current = [r for r in rows if r['method'] == arm]
        summary.append(dict(method=arm, sources=len(ids), reference_photos=len(real), generation_runs=len(current),
                            **{metric: float(np.mean([r[metric] for r in current]))
                               for metric in ('fid','kid','kid_x1000')}))
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out/f'{prefix}_per_run.csv', rows)
    save_csv(args.out/f'{prefix}_summary.csv', summary)
    protocol = dict(
        package='clean-fid=='+version('clean-fid'), torch=torch.__version__, device=args.device,
        source='https://github.com/GaParmar/clean-fid', weights_url=WEIGHT_URL, weights_sha256=WEIGHT_HASH,
        features='2048-dimensional pooled Inception-v3 activations. Clean-FID mode clean (PIL bicubic RGB resize to 299). Both sides retain their stored letterboxing.',
        fid='Sample mean and covariance (ddof=1). For n<2048 the cross-covariance trace uses the equivalent sample-space singular values.',
        kid='Clean-FID polynomial kernel (x.dot(y)/2048+1)^3. Within-set diagonals omitted. kid is unscaled. kid_x1000 is 1000 times kid.',
        kid_subset_size=subset_size, kid_subsets=subsets, kid_seed=342,
        aggregation='All arms and runs share the real reference pool. Each run uses one generation per source per arm. Summary is the arithmetic mean across runs.',
        reference_pool=reference_details,
        excluded_triplets=excluded,
        cases={run:[dict(source=i, case=records[i][0], seed=records[i][1]) for i in ids]
               for run, records in runs.items()},
    )
    (args.out/f'{prefix}_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')


if __name__ == '__main__':
    main()
