"""Compare correct and mismatched category prompts on the fitted decoder's fixed validation views."""
import argparse
from contextlib import closing
import csv
import os
from pathlib import Path

import numpy as np
import torch

from compact_dataset import open_db
from llava_features import FrozenLlavaEncoder
from train_llava_repair import ROOT, OneView, SketchDecoder, batches, decode, file_sha256, write_json


def stroke_f1(prediction, target):
    axes = (1, 2, 3)
    total = prediction.sum(axes) + target.sum(axes)
    hits = (prediction & target).sum(axes)
    return torch.where(total > 0, 2 * hits.double() / total.clamp_min(1), 1.).cpu().numpy()


def paired_interval(differences, seed, resamples):
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for start in range(0, resamples, 64):
        part = means[start:start + 64]
        indices = rng.integers(len(differences), size=(len(part), len(differences)))
        part[:] = differences[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'runs/llava_repair_80_10_10/best.pt')
    parser.add_argument('--db', type=Path, default=ROOT/'data/quickdraw_80_10_10/sketches.sqlite3')
    parser.add_argument('--out', type=Path, help='Defaults to the checkpoint directory')
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    recipe = state['recipe']
    threshold = state['threshold']
    if file_sha256(args.db) != recipe['db_sha256']:
        raise ValueError('The supplied database differs from the checkpoint training recipe')
    data = OneView(args.db, 'val', recipe['size'], recipe['seed'])
    if len(data) != recipe['validation_sources']:
        raise ValueError('The validation source count differs from the training run')
    labels = sorted(data.base.prompts)
    if len(labels) < 2:
        raise ValueError('At least two categories are required to construct a mismatched prompt')
    wrong = dict(zip(labels, labels[1:] + labels[:1], strict=True))
    with closing(open_db(args.db)) as conn:
        keys = [f'quickdraw_{row[0]}' for row in conn.execute(
            "SELECT key_id FROM sketches WHERE split='val' ORDER BY idx")]
    if len(set(keys)) != len(data):
        raise ValueError('Expected one distinct source ID per validation drawing')

    encoder = FrozenLlavaEncoder(recipe['weights'], device, vision_size=recipe['vision_size'])
    model = SketchDecoder(encoder.hidden_size).to(device, memory_format=torch.channels_last)
    model.load_state_dict(state['decoder'])
    model.eval()
    out = args.out or args.checkpoint.parent
    out.mkdir(parents=True, exist_ok=True)
    results_file = out/'prompt_validation_per_source.csv'
    temporary = results_file.with_suffix('.csv.partial')
    scores = np.empty((len(data), 3), dtype=np.float64)
    loader = batches(data, range(len(data)), recipe['batch_size'], args.workers, device)
    offset = 0
    with temporary.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_id', 'corruption', 'severity', 'correct_prompt', 'wrong_prompt',
                         'correct_stroke_f1', 'wrong_stroke_f1', 'correct_minus_wrong',
                         'raw_stroke_f1', 'correct_minus_raw'])
        for raw, target, prompts, variants in loader:
            x = raw.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
            y = target.to(device, non_blocking=True).bool()
            changed_prompts = [wrong[p] for p in prompts]
            current = scores[offset:offset + len(raw)]
            current[:, 2] = stroke_f1(x.bool(), y)
            for column, text in enumerate((prompts, changed_prompts)):
                features = encoder.encode(raw, text)
                prediction = decode(model, x, features, device).sigmoid() >= threshold
                current[:, column] = stroke_f1(prediction, y)
            for j, (correct_f1, wrong_f1, raw_f1) in enumerate(current):
                kind, level = data.variants[variants[j].item()]
                writer.writerow([keys[offset+j], kind, level, prompts[j], changed_prompts[j],
                                 correct_f1, wrong_f1, correct_f1 - wrong_f1, raw_f1, correct_f1 - raw_f1])
            offset += len(raw)
    if offset != len(data) or not np.isfinite(scores).all():
        raise RuntimeError('Incomplete or invalid validation scores')
    os.replace(temporary, results_file)
    delta = scores[:, 0] - scores[:, 1]
    gain = scores[:, 0] - scores[:, 2]
    bootstrap_seed, resamples = 342, 2000
    saved_score = state['validation']['repaired']['macro_stroke_f1']
    saved_raw = state['validation']['raw']['macro_stroke_f1']
    result = dict(
        checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=file_sha256(args.checkpoint),
        epoch=state['epoch'], database_sha256=recipe['db_sha256'], evaluation_split='val',
        validation_sources=len(data), views_per_source=1, threshold=threshold,
        prompt_permutation=wrong, correct_macro_stroke_f1=float(scores[:, 0].mean()),
        wrong_macro_stroke_f1=float(scores[:, 1].mean()), correct_minus_wrong=float(delta.mean()),
        paired_95pct_percentile_interval=paired_interval(delta, bootstrap_seed, resamples),
        bootstrap_unit='original validation drawing', bootstrap_resamples=resamples,
        bootstrap_seed=bootstrap_seed, checkpoint_correct_macro_stroke_f1=saved_score,
        correct_reproduction_delta=float(scores[:, 0].mean() - saved_score),
        raw_macro_stroke_f1=float(scores[:, 2].mean()), correct_minus_raw=float(gain.mean()),
        correct_minus_raw_95pct_percentile_interval=paired_interval(gain, bootstrap_seed, resamples),
        checkpoint_raw_macro_stroke_f1=saved_raw, raw_reproduction_delta=float(scores[:, 2].mean() - saved_raw),
    )
    write_json(out/'prompt_validation.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
