"""Evaluate frozen sketch repair methods on all fixed QuickDraw test inputs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import time

import cv2
import lpips
import numpy as np
import torch
from torch.nn import functional as F

from compact_dataset import EVAL_VARIANTS
from llava_features import FrozenLlavaEncoder, WEIGHT_SHA256
from llava_prompt_validation import paired_interval
from llava_sketch_lpips import lpips_input
from paired_lpips import ALEX_HASH
from repair import PromptRepair, encode_text, pass_model
from train_llava_repair import ROOT, OneView, SketchDecoder, batches, decode, file_sha256, write_json

ARMS = ('raw', 'llava', 'vit', 'published', 'published_gan', 'classical')
MEANS = ('stroke_f1', 'stroke_f1_tol2', 'lpips')
FRACTIONS = {'missing_ink_recall': ('restored_missing', 'missing'),
             'added_ink_removal': ('removed_extra', 'extra'),
             'surviving_ink_retention': ('retained', 'surviving')}
RUN = ROOT/'runs/llava_test_comparison'


def read_manifest(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, records):
    tmp = path.with_suffix('.csv.partial')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def write_condition(path, gray):
    temp = path.with_name(path.stem + '.partial.png')
    if not cv2.imwrite(str(temp), gray, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f'Unable to write {temp}')
    os.replace(temp, path)


def expand_radius2(mask):
    # All 13 integer offsets within Euclidean radius 2.
    out = F.max_pool2d(mask.float(), 3, 1, 1).bool()
    out[:, :, 2:, :] |= mask[:, :, :-2, :]
    out[:, :, :-2, :] |= mask[:, :, 2:, :]
    out[:, :, :, 2:] |= mask[:, :, :, :-2]
    out[:, :, :, :-2] |= mask[:, :, :, 2:]
    return out


def f1(precision, recall):
    return torch.where(precision + recall > 0,
                       2 * precision * recall / (precision + recall), 0.)


def measure(ink, observed, truth, perceptual):
    predicted = ink >= 128
    def area(mask):
        return mask.sum((1, 2, 3))
    n_pred, n_true = area(predicted), area(truth)
    exact = torch.where(n_pred + n_true > 0,
                        2. * area(predicted & truth).double() / (n_pred+n_true).clamp_min(1), 1.)
    precision = area(predicted & expand_radius2(truth)).double() / n_pred.clamp_min(1)
    recall = area(truth & expand_radius2(predicted)).double() / n_true.clamp_min(1)
    tolerant = torch.where(n_pred + n_true == 0, 1., f1(precision, recall))
    missing, extra, surviving = truth & ~observed, observed & ~truth, truth & observed
    distances = perceptual(lpips_input(truth), lpips_input(ink.float()/255)).flatten()
    metrics = dict(stroke_f1=exact, stroke_f1_tol2=tolerant, lpips=distances,
                   restored_missing=area(predicted & missing), missing=area(missing),
                   removed_extra=area(~predicted & extra), extra=area(extra),
                   retained=area(predicted & surviving), surviving=area(surviving))
    return [dict(zip(metrics, row)) for row in torch.stack(list(metrics.values()), dim=1).cpu().tolist()]


class Repairs:
    def __init__(self, device, dataset):
        from classical_sketch_repair import repair
        sys.path.append(str(ROOT/'runs/published/pydeps'))
        from published import load_model, MODEL_SHA256, GAN_SHA256

        self.device = device
        self.classical = repair
        checkpoint = ROOT/'runs/llava_repair_80_10_10/best.pt'
        vit_checkpoint = ROOT/'runs/sketch_followup/repair/best.pt'
        llava = torch.load(checkpoint, map_location='cpu', weights_only=True)
        recipe = llava['recipe']
        if file_sha256(dataset.base.db) != recipe['db_sha256'] or recipe['size'] != dataset.base.size:
            raise ValueError('Test recipe differs from the validation checkpoint')
        self.encoder = FrozenLlavaEncoder(Path(recipe['weights']), device, vision_size=recipe['vision_size'])
        self.decoder = SketchDecoder(recipe['hidden_size']).to(device, memory_format=torch.channels_last).eval()
        self.decoder.load_state_dict(llava['decoder'])
        self.llava_cut = llava['threshold']
        weights = torch.load(vit_checkpoint, map_location='cpu', weights_only=True)
        self.vit = PromptRepair().to(device).eval()
        self.vit.load_state_dict(weights['model'])
        self.vit_cut = weights['threshold']
        prompts = dataset.base.prompts
        self.prompt_idx = {p: i for i,p in enumerate(prompts)}
        self.features, self.masks = encode_text(prompts, ROOT/'runs/weights/sd15', device)
        self.published = {}
        for arm, filename in (('published','sketch_mse.t7'), ('published_gan','sketch_gan.t7')):
            model, mean, std = load_model(ROOT/'runs/published/weights'/filename)
            self.published[arm] = (model.to(device, memory_format=torch.channels_last).eval(), mean, std)
        hub = ROOT/'runs/photo_metrics/lpips_cache/hub'
        torch.hub.set_dir(str(hub))
        if file_sha256(hub/'checkpoints/alexnet-owt-7be5be79.pth') != ALEX_HASH:
            raise ValueError('Unexpected LPIPS feature weights')
        self.lpips = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval()
        self.protocol = dict(db_sha256=recipe['db_sha256'], llava_decoder=file_sha256(checkpoint),
                             llava_backbone=WEIGHT_SHA256, llava_threshold=self.llava_cut,
                             vit=file_sha256(vit_checkpoint), vit_threshold=self.vit_cut,
                             published_weights=MODEL_SHA256, published_gan_weights=GAN_SHA256, lpips_alexnet=ALEX_HASH,
                             classical=file_sha256(ROOT/'experiment/classical_sketch_repair.py'),
                             grid='256 pixel white ink on black. All arms see exactly the same damaged pixels.',
                             vit_resampling='Nearest 2x to pilot inference grid 512; average four predicted probabilities before applying the fixed checkpoint threshold.',
                             published='Both official fully convolutional networks receive checkpoint-specific normalized grayscale at native 256 in float32. Grayscale outputs preserved for LPIPS and diffusion. Exact and tolerant F1 threshold at 128/255.',
                             metrics='Per-drawing mean exact F1, many-to-one stroke proximity F1 at Euclidean radius 2, LPIPS-Alex v0.1 on 256px grayscale repeated across RGB. Ink edit rates aggregate pixel counts.',
                             torch=str(torch.__version__))

    def predictions(self, raw, prompts):
        x = raw.to(self.device, dtype=torch.float32, memory_format=torch.channels_last) / 255
        yield 'raw', raw.to(self.device)
        features = self.encoder.encode(raw, list(prompts))
        output = decode(self.decoder, x, features, self.device)
        yield 'llava', (output.sigmoid() >= self.llava_cut).byte()*255
        idx = [self.prompt_idx[p] for p in prompts]
        output = pass_model(self.vit, F.interpolate(x, scale_factor=2, mode='nearest'),
                            self.features[idx].to(self.device), self.masks[idx].to(self.device), self.device)
        yield 'vit', (F.avg_pool2d(output.sigmoid(),2) >= self.vit_cut).byte()*255
        for arm, (model, mean, std) in self.published.items():
            paper = (1-x-mean)/std
            # Chunks bound activation memory for the published networks.
            cleaned = torch.cat([model(part) for part in paper.split(4)])
            yield arm, ((1-cleaned).clamp(0,1)*255).round().byte()
        repaired = np.stack([self.classical(im[0]) for im in raw.numpy()])
        yield 'classical', torch.from_numpy(repaired[:,None]).to(self.device)


def aggregate(out):
    all_records = []
    for partition in ('panel', 'remainder'):
        chunks = sorted((out/'measurement_chunks'/partition).glob('*.csv'))
        for chunk in chunks:
            with chunk.open() as f:
                all_records.extend(csv.DictReader(f))
    cases = read_manifest(out/'test_cases.jsonl')
    ids = [r['case_id'] for r in cases]
    index = {(row['case_id'], row['arm']):row for row in all_records}
    if len(index) != len(all_records) or set(index) != {(i,m) for i in ids for m in ARMS}:
        raise ValueError('Incomplete or duplicate test observations')
    all_records = [index[i, m] for i in ids for m in ARMS]
    write_csv(out/'sketch_per_source.csv', all_records)
    groups = defaultdict(list)
    for r in all_records:
        groups['all',r['arm']].append(r)
        groups[r['corruption'],r['arm']].append(r)
        groups[r['corruption']+'_'+r['severity'],r['arm']].append(r)
    summary = []
    for (group, arm), rows in groups.items():
        means = {k:float(np.mean([float(r[k]) for r in rows])) for k in MEANS}
        rates = {}
        for label,(num,den) in FRACTIONS.items():
            denominator = sum(float(r[den]) for r in rows)
            rates[label] = sum(float(r[num]) for r in rows)/denominator if denominator else ''
        summary.append(dict(group=group, arm=arm, sources=len(rows), **means, **rates))
    write_csv(out/'sketch_summary.csv', summary)
    paired = []
    for method in ARMS:
        if method == 'llava':
            continue
        for metric in MEANS:
            diffs = np.array([float(index[i,'llava'][metric])-float(index[i,method][metric]) for i in ids])
            lo,hi = paired_interval(diffs,342,2000)
            paired.append(dict(comparison='llava_minus_'+method, metric=metric, sources=len(ids),
                               mean=float(diffs.mean()), low95=lo, high95=hi))
    write_csv(out/'sketch_paired.csv', paired)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('partition', choices=['panel','remainder','summarize'])
    p.add_argument('--out', type=Path, default=RUN)
    p.add_argument('--db', type=Path, default=ROOT/'data/quickdraw_80_10_10/sketches.sqlite3')
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    out = args.out
    if args.partition == 'summarize':
        aggregate(out)
        return
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ds = OneView(args.db, 'test', 256, 342)
    cases = read_manifest(out/'test_cases.jsonl')
    panel = read_manifest(out/'panel.jsonl')
    panel_ids = {r['case_id'] for r in panel}
    if sorted(r['source_index'] for r in cases) != list(range(len(ds))) or len(panel_ids)!=len(panel):
        raise ValueError('Test manifest does not match source coverage')
    lookup = {r['source_index']:r for r in cases}
    indices = [r['source_index'] for r in cases if (r['case_id'] in panel_ids) == (args.partition=='panel')]
    for arm in ('clean',*ARMS):
        (out/'conditions'/arm).mkdir(parents=True, exist_ok=True)
    chunks = out/'measurement_chunks'/args.partition
    chunks.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    models = Repairs(device, ds)
    protocol = dict(**models.protocol, test_manifest=file_sha256(out/'test_cases.jsonl'),
                    panel_manifest=file_sha256(out/'panel.jsonl'), scoring_code=file_sha256(Path(__file__)),
                    batch=args.batch, split='test', chunk_size=80)
    protocol_path = chunks/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError('Existing results belong to a different protocol')
    write_json(protocol_path, protocol)
    start = time.monotonic()
    completed = []
    for offset in range(0,len(indices),80):
        segment = indices[offset:offset+80]
        destination = chunks/f'{offset:05d}.csv'
        if destination.exists():
            with destination.open() as f:
                rows = list(csv.DictReader(f))
            if (len(rows)!=len(segment)*len(ARMS) or
                any(not (out/'conditions'/arm/(lookup[i]['case_id']+'.png')).is_file()
                    for i in segment for arm in ('clean',*ARMS))):
                raise ValueError(f'Incomplete cached segment {destination}')
            completed.extend(segment)
    done = set(completed)
    remaining = [i for i in indices if i not in done]
    loader = batches(ds,remaining,args.batch,3,device)
    # Each committed 80-source segment is contiguous and aligned to the minibatch.
    if 80 % args.batch:
        p.error('Batch size must divide chunk size 80')
    offset_map = {i:j for j,i in enumerate(indices)}
    records = []
    seen = 0
    for raw, clean, prompts, variants in loader:
        selected = remaining[seen:seen+len(raw)]
        batch_rows = [lookup[i] for i in selected]
        names = [r['case_id'] for r in batch_rows]
        for j,(i,r,name) in enumerate(zip(selected,batch_rows,names,strict=True)):
            meta = ds.base.metadata(i*len(ds.variants)+ds.variant_offsets[i])
            if name!=meta['id'] or prompts[j]!=meta['prompt'] or list(EVAL_VARIANTS[variants[j]])!=[r['corruption'],r['severity']]:
                raise ValueError(f'Case identity or corruption mismatch for {name}')
            write_condition(out/'conditions/clean'/(name+'.png'),clean[j,0].numpy())
        truth, observed = clean.to(device).bool(), raw.to(device).bool()
        for arm, ink in models.predictions(raw, prompts):
            values = measure(ink, observed, truth, models.lpips)
            for r,name,im,scores in zip(batch_rows,names,ink[:,0].cpu().numpy(),values, strict=True):
                if not np.isfinite(list(scores.values())).all():
                    raise ValueError(f'Nonfinite values for {name} {arm}')
                write_condition(out/'conditions'/arm/(name+'.png'), im)
                records.append(dict(case_id=name, category=r['category'], corruption=r['corruption'],
                                    severity=r['severity'], arm=arm, **scores))
        seen += len(raw)
        position = offset_map[selected[-1]]+1
        if position % 80 == 0 or position==len(indices):
            first = position - len(records)//len(ARMS)
            write_csv(chunks/f'{first:05d}.csv',records)
            records = []
            if position%400==0 or position==len(indices):
                print(f'{args.partition}: {position}/{len(indices)} cases; elapsed {time.monotonic()-start:.1f}s',flush=True)
    if records or seen!=len(remaining):
        raise RuntimeError('Uncommitted measurements')
    print(f'Completed {args.partition} ({len(indices)} sources)', flush=True)


if __name__ == '__main__':
    main()
