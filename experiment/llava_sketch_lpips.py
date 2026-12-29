"""Measure paired sketch LPIPS for the fixed LLaVA validation views.

From the project root run .venv-experiment/bin/python experiment/llava_sketch_lpips.py.
The existing training checkpoint and cached AlexNet weights are required.
"""
import argparse
import csv
from contextlib import closing
from importlib.metadata import version
import json
from pathlib import Path

import lpips
import numpy as np
import torch

from compact_dataset import open_db
from llava_features import FrozenLlavaEncoder, WEIGHT_SHA256
from llava_prompt_validation import paired_interval, stroke_f1
from paired_lpips import ALEX_HASH
from train_llava_repair import ROOT, OneView, SketchDecoder, batches, decode, file_sha256, write_json


def lpips_input(ink):
    """Encode white ink on black as three equal float channels in [-1,1]."""
    return (ink.float() * 2 - 1).expand(-1, 3, -1, -1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'runs/llava_repair_80_10_10/best.pt')
    parser.add_argument('--db', type=Path, default=ROOT / 'data/quickdraw_80_10_10/sketches.sqlite3')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    out = args.checkpoint.parent
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    recipe = state['recipe']
    training = json.loads((out / 'training.json').read_text())
    epoch_report = next(row for row in training['history'] if row['epoch'] == state['epoch'])
    if epoch_report != state['validation'] or epoch_report['threshold'] != state['threshold']:
        raise ValueError('The checkpoint does not match its validation log')
    backbone_path = Path(recipe['weights']) / 'model.safetensors'
    torch.hub.set_dir(str(ROOT / 'runs/photo_metrics/lpips_cache/hub'))
    alexnet_path = Path(torch.hub.get_dir()) / 'checkpoints/alexnet-owt-7be5be79.pth'
    calibration_path = Path(lpips.__file__).parent / 'weights/v0.1/alex.pth'
    hashes = {'db': file_sha256(args.db), 'checkpoint': file_sha256(args.checkpoint),
              'llava_backbone': file_sha256(backbone_path), 'alexnet': file_sha256(alexnet_path),
              'lpips_calibration': file_sha256(calibration_path)}
    if (hashes['db'], hashes['llava_backbone'], hashes['alexnet']) != (recipe['db_sha256'], WEIGHT_SHA256, ALEX_HASH):
        raise ValueError('Unexpected dataset, LLaVA or AlexNet weights')

    data = OneView(args.db, 'val', recipe['size'], recipe['seed'])
    with closing(open_db(args.db)) as conn:
        ids = [f'quickdraw_{key}' for (key,) in conn.execute("SELECT key_id FROM sketches WHERE split='val' ORDER BY idx")]
    if len(data) != recipe['validation_sources'] or len(set(ids)) != len(data):
        raise ValueError('Expected the complete validation cohort with unique source IDs')
    model = SketchDecoder(recipe['hidden_size']).to(device, memory_format=torch.channels_last)
    model.load_state_dict(state['decoder'])
    model.eval()
    encoder = FrozenLlavaEncoder(recipe['weights'], device, vision_size=recipe['vision_size'])
    metric = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval()
    loader = batches(data, range(len(data)), recipe['batch_size'], args.workers, device)
    per_source = out / 'sketch_lpips_per_source.csv'
    temporary = per_source.with_suffix('.csv.partial')
    scores = np.empty((len(data), 4), dtype=np.float64)
    offset = 0
    with temporary.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_id', 'corruption', 'severity', 'prompt', 'raw_lpips', 'repaired_lpips',
                         'repaired_minus_raw_lpips', 'raw_stroke_f1', 'repaired_stroke_f1'])
        for step, (raw, clean, prompts, variants) in enumerate(loader):
            x = raw.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
            target = clean.to(device, non_blocking=True).bool()
            features = encoder.encode(raw, prompts)
            repaired = decode(model, x, features, device).sigmoid() >= state['threshold']
            predictions = torch.cat((lpips_input(x), lpips_input(repaired)))
            reference = lpips_input(target)
            distances = metric(torch.cat((reference, reference)), predictions).flatten().cpu().numpy()
            current = scores[offset:offset + len(raw)]
            current[:, 0], current[:, 1] = np.split(distances, 2)
            current[:, 2] = stroke_f1(x.bool(), target)
            current[:, 3] = stroke_f1(repaired, target)
            for j, (raw_distance, repair_distance, raw_f1, repair_f1) in enumerate(current):
                damage, severity = data.variants[int(variants[j])]
                writer.writerow((ids[offset+j], damage, severity, prompts[j], raw_distance, repair_distance,
                                 repair_distance - raw_distance, raw_f1, repair_f1))
            offset += len(raw)
            if (step + 1) % 50 == 0:
                print(f'Scored {offset:,} of {len(data):,} validation drawings', flush=True)
    if offset != len(data) or not np.isfinite(scores).all():
        raise RuntimeError('Invalid measurements or incomplete validation coverage')
    raw_lpips, repaired_lpips, raw_f1, repaired_f1 = scores.mean(axis=0).tolist()
    expected_f1 = [epoch_report[arm]['macro_stroke_f1'] for arm in ('raw', 'repaired')]
    if not np.allclose([raw_f1, repaired_f1], expected_f1, rtol=0, atol=1e-10):
        raise RuntimeError(f'Rescored stroke F1 differs from training: {[raw_f1, repaired_f1]} vs {expected_f1}')
    delta = scores[:, 1] - scores[:, 0]
    seed, resamples = 342, 10000
    summary = dict(split='validation', metric='LPIPS-Alex v0.1, lower is closer',
                   reference='intact QuickDraw sketch', raw='fixed validation condition',
                   repaired='correct category prompt and binary repair at the selected checkpoint threshold',
                   sources=len(data), views_per_source=1, size=recipe['size'], threshold=state['threshold'],
                   checkpoint_epoch=state['epoch'], checkpoint=str(args.checkpoint), sha256=hashes,
                   device=str(device), torch=torch.__version__, torchvision=version('torchvision'), lpips=version('lpips'),
                   preprocessing='Native resolution; white ink on black, repeated over float32 RGB channels in [-1,1].',
                   mean_raw_lpips=raw_lpips, mean_repaired_lpips=repaired_lpips,
                   repaired_minus_raw_lpips=float(delta.mean()),
                   repaired_minus_raw_95pct_percentile_interval=paired_interval(delta, seed, resamples),
                   bootstrap_unit='original validation drawing', bootstrap_seed=seed, bootstrap_resamples=resamples,
                   raw_stroke_f1=raw_f1, repaired_stroke_f1=repaired_f1,
                   logged_raw_stroke_f1=expected_f1[0], logged_repaired_stroke_f1=expected_f1[1],
                   stroke_f1_tolerance=1e-10,
                   method_source='https://github.com/richzhang/PerceptualSimilarity')
    temporary.replace(per_source)
    write_json(out / 'sketch_lpips.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
