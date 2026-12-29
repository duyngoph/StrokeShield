"""Fit a spatial sketch decoder using frozen, jointly image/text-conditioned LLaVA features."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from compact_dataset import CompactSketchDataset, EVAL_VARIANTS, open_db
from repair import Conv, loss_fn

ROOT = Path(__file__).resolve().parents[1]
TRAIN_VARIANTS = tuple(v for v in EVAL_VARIANTS if v[0] != 'warp')
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
VERSION = 1


class SketchDecoder(nn.Module):
    """Use LLaVA's joint representation to modulate a spatial encoder/decoder."""
    def __init__(self, hidden_size):
        super().__init__()
        self.full = Conv(1, 8)
        self.half_res = Conv(8, 16, 2)
        self.quarter = Conv(16, 24, 2)
        self.eighth = Conv(24, 32, 2)
        self.condition = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 64))
        self.bottleneck = Conv(32, 32)
        self.up4 = Conv(32 + 24, 24)
        self.up2 = Conv(24 + 16, 16)
        self.up1 = Conv(16 + 8, 8)
        self.output = nn.Conv2d(8, 1, 1)

    def forward(self, x, conditioning):
        full = self.full(x)
        half = self.half_res(full)
        quarter = self.quarter(half)
        low = self.eighth(quarter)
        scale, shift = self.condition(conditioning.float()).chunk(2, dim=-1)
        z = self.bottleneck(low * (1 + scale[:, :, None, None]) + shift[:, :, None, None])
        for skip, block in ((quarter, self.up4), (half, self.up2), (full, self.up1)):
            z = F.interpolate(z, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            z = block(torch.cat((z, skip), dim=1))
        return self.output(z).float() + 2 * (2 * x - 1)


class OneView(Dataset):
    """One category-balanced, deterministically assigned corruption per original drawing."""
    def __init__(self, db, split, size, seed):
        self.variants = TRAIN_VARIANTS if split == 'train' else EVAL_VARIANTS
        self.base = CompactSketchDataset(db, split=split, seed=seed, size=size,
                                         variants=self.variants, include_changed=False)
        with closing(open_db(db)) as conn:
            rows = conn.execute('SELECT category FROM sketches WHERE split=? ORDER BY idx', (split,))
            categories = [row[0] for row in rows]
        self.categories = sorted(set(categories))
        category_index = {c: i for i, c in enumerate(self.categories)}
        ranks = Counter()
        self.variant_offsets = []
        for c in categories:
            self.variant_offsets.append((ranks[c] + category_index[c] + seed) % len(self.variants))
            ranks[c] += 1
        self.epoch = 0

    def set_epoch(self, epoch):
        self.base.set_epoch(epoch)
        self.epoch = epoch if self.base.split == 'train' else 0

    def __len__(self):
        return len(self.variant_offsets)

    def __getitem__(self, idx):
        variant = (self.variant_offsets[idx] + self.epoch) % len(self.variants)
        row = self.base[idx * len(self.variants) + variant]
        return row['input'], row['target'], row['prompt'], variant


def write_checkpoint(path, state):
    temporary = path.with_suffix('.partial')
    torch.save(state, temporary)
    os.replace(temporary, path)


def write_json(path, state):
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def batches(data, order, batch_size, workers, device):
    args = dict(batch_size=batch_size, sampler=order, num_workers=workers,
                pin_memory=device.type == 'cuda')
    if workers:
        args['prefetch_factor'] = 2
    return DataLoader(data, **args)


def decode(model, x, conditioning, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        return model(x, conditioning)


def init_totals():
    # Per-source F1 sum, sources, missing restored / total, extra removed / total,
    # surviving ink retained / total. Accumulate per corruption/severity.
    return torch.zeros((1 + len(THRESHOLDS), len(EVAL_VARIANTS), 8), dtype=torch.float64)


def add_metrics(totals, logits, x, target, variant):
    target = target.bool()
    observed = x.bool()
    missing = target & ~observed
    extra = observed & ~target
    surviving = observed & target
    dims = (1, 2, 3)
    positives = target.sum(dims)
    missing_count = missing.sum(dims)
    extra_count = extra.sum(dims)
    surviving_count = surviving.sum(dims)
    prob = logits.sigmoid()
    stats = []
    for pred in [observed] + [prob >= t for t in THRESHOLDS]:
        denom = pred.sum(dims) + positives
        f1 = torch.where(denom > 0, (2 * (pred & target).sum(dims)).double() / denom.clamp_min(1), 1.)
        stats.append(torch.stack((f1, torch.ones_like(f1), (pred & missing).sum(dims),
                                  missing_count, (~pred & extra).sum(dims), extra_count,
                                  (pred & surviving).sum(dims), surviving_count), dim=1))
    values = torch.stack(stats).cpu()
    totals.index_add_(1, variant, values)


def metrics(values):
    f1, n, missing_hits, missing, extra_hits, extra, kept, intact = values.tolist()
    return dict(sources=int(n), macro_stroke_f1=f1 / n if n else None,
                missing_ink_recall=missing_hits / missing if missing else None,
                added_ink_removal=extra_hits / extra if extra else None,
                surviving_ink_retention=kept / intact if intact else None)


def validation_report(totals):
    pooled = [metrics(v.sum(0)) for v in totals]
    choice = max(range(1, len(pooled)), key=lambda i: pooled[i]['macro_stroke_f1'])
    def breakdown(idx):
        return {f'{kind}_{level}': metrics(vals)
                for (kind, level), vals in zip(EVAL_VARIANTS, totals[idx], strict=True)}
    return dict(threshold=THRESHOLDS[choice - 1], raw=pooled[0], repaired=pooled[choice],
                raw_by_variant=breakdown(0), repaired_by_variant=breakdown(choice),
                threshold_macro_f1={str(t): v['macro_stroke_f1'] for t, v in zip(THRESHOLDS, pooled[1:])})


def file_sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', type=Path, default=ROOT/'data/quickdraw_80_10_10/sketches.sqlite3')
    p.add_argument('--weights', type=Path, default=ROOT/'runs/weights/llava_onevision_0_5b')
    p.add_argument('--out', type=Path, default=ROOT/'runs/llava_repair_80_10_10')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--vision-size', type=int, default=112)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--seed', type=int, default=342)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--checkpoint-seconds', type=float, default=45)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.checkpoint_seconds, args.lr) <= 0 or args.workers < 0:
        p.error('Expected positive epochs, batch size, checkpoint interval and learning rate')
    if args.vision_size < 14 or args.vision_size % 14:
        p.error('Expected a positive multiple of 14 for --vision-size')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    from llava_features import FrozenLlavaEncoder
    encoder = FrozenLlavaEncoder(args.weights.resolve(), device, vision_size=args.vision_size)
    model = SketchDecoder(encoder.hidden_size).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    train = OneView(args.db, 'train', args.size, args.seed)
    val = OneView(args.db, 'val', args.size, args.seed)
    recipe = dict(version=VERSION, db_sha256=file_sha256(args.db), size=args.size,
                  vision_size=args.vision_size, hidden_size=encoder.hidden_size,
                  weights=str(args.weights.resolve()), seed=args.seed, lr=args.lr,
                  batch_size=args.batch_size, train_variants=TRAIN_VARIANTS,
                  validation_variants=EVAL_VARIANTS, train_sources=len(train),
                  validation_sources=len(val), trainable_parameters=sum(p.numel() for p in model.parameters()))
    resume_file = args.out/'latest.pt'
    state = dict(epoch=0, phase='train', offset=0, updates=0, loss_sum=0.,
                 val_totals=init_totals(), history=[], best_f1=-1.)
    if resume_file.exists():
        saved = torch.load(resume_file, map_location='cpu', weights_only=True)
        if saved['recipe'] != recipe:
            raise ValueError('Checkpoint recipe differs from this command. Use a fresh --out.')
        model.load_state_dict(saved['decoder'])
        optimizer.load_state_dict(saved['optimizer'])
        state = saved['state']
    print(json.dumps(dict(event='start', recipe=recipe, epoch=state['epoch'],
                          phase=state['phase'], offset=state['offset']), default=str), flush=True)

    def save():
        write_checkpoint(resume_file, dict(recipe=recipe, decoder=model.state_dict(),
                                           optimizer=optimizer.state_dict(), state=state))
        progress = {k: state[k] for k in ('epoch','phase','offset','updates')}
        write_json(args.out/'progress.json', {**progress, 'updated_unix':time.time(),
                                              'status':'complete' if state['epoch'] >= args.epochs else 'running',
                                              'train_sources':len(train), 'validation_sources':len(val)})
        print(json.dumps(progress), flush=True)

    tick = time.monotonic()
    while state['epoch'] < args.epochs:
        epoch = state['epoch']
        phase = state['phase']
        training = phase == 'train'
        model.train(training)
        data = train if training else val
        data.set_epoch(epoch)
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist() if training else range(len(data))
        start = state['offset']
        loader = batches(data, order[start:], args.batch_size, args.workers, device)
        for raw, target, prompts, variant in loader:
            features = encoder.encode(raw, list(prompts)).to(device).detach().clone()
            x = raw.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
            y = target.to(device, non_blocking=True, memory_format=torch.channels_last).float().div_(255)
            with torch.set_grad_enabled(training):
                logits = decode(model, x, features, device)
                if training:
                    loss = loss_fn(logits, x, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                    optimizer.step()
                    state['updates'] += 1
                    state['loss_sum'] += loss.item() * len(raw)
                else:
                    add_metrics(state['val_totals'], logits, x, y, variant)
            state['offset'] += len(raw)
            if time.monotonic() - tick >= args.checkpoint_seconds:
                save()
                tick = time.monotonic()
        if state['offset'] != len(data):
            raise RuntimeError('Incomplete source coverage')
        if training:
            state.update(phase='validation', offset=0)
        else:
            report = validation_report(state['val_totals'])
            if report['repaired']['sources'] != len(val):
                raise RuntimeError('Incomplete validation statistics')
            report.update(epoch=epoch+1, training_sources=len(train), updates=state['updates'],
                          train_loss=state['loss_sum']/len(train))
            state['history'].append(report)
            score = report['repaired']['macro_stroke_f1']
            if score > state['best_f1']:
                state['best_f1'] = score
                write_checkpoint(args.out/'best.pt', dict(decoder=model.state_dict(), recipe=recipe,
                                 threshold=report['threshold'], epoch=epoch+1, validation=report))
            state.update(epoch=epoch+1, phase='train', offset=0, loss_sum=0., val_totals=init_totals())
            write_json(args.out/'training.json', dict(recipe=recipe, history=state['history']))
            print(json.dumps(dict(event='validation', epoch=epoch+1, raw=report['raw'],
                                  repaired=report['repaired'], threshold=report['threshold'])), flush=True)
        save()
        tick = time.monotonic()
    print(json.dumps(dict(event='complete', epochs=state['epoch'], updates=state['updates'],
                          best_validation_macro_f1=state['best_f1'])), flush=True)


if __name__ == '__main__':
    main()
