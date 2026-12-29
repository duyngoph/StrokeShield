#!/usr/bin/env python3
"""Download a bounded COCO/QuickDraw subset and build deterministic repair pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import time
import urllib.parse
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
COCO = 'http://images.cocodataset.org'
QUICKDRAW = 'https://storage.googleapis.com/quickdraw_dataset/full/simplified/'


def stable_seed(text, seed):
    return int.from_bytes(hashlib.sha256(f'{seed}:{text}'.encode()).digest()[:8], 'big')


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    tmp = path.with_suffix(path.suffix + '.part')
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, tmp.open('wb') as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            tmp.replace(path)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def save_png(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.jsonl.part')
    with tmp.open('w') as out:
        for row in rows:
            out.write(json.dumps(row) + '\n')
    tmp.replace(path)


def corrupt(clean, kind, severity, seed):
    """White foreground. Return corrupted pixels and the explicit erasure region.

    An erasure mask is meaningful only for the known-hole experiment. It is not
    a general validity mask for added strokes or warps.
    """
    rng = np.random.default_rng(seed)
    size = clean.shape[0]
    result = clean.copy()
    holes = np.zeros_like(clean)
    if kind in ('erase', 'mixed'):
        ys, xs = np.nonzero(clean)
        if len(xs):
            for _ in range(2 * severity):
                i = int(rng.integers(len(xs)))
                radius = int(rng.integers(max(2, size // 60), max(3, size // 24)))
                cv2.circle(holes, (int(xs[i]), int(ys[i])), radius * severity, 255, -1)
            result[holes > 0] = 0
    if kind in ('extra', 'mixed'):
        for _ in range(2 * severity):
            points = rng.integers(0, size, size=(3, 2), dtype=np.int32)
            cv2.polylines(result, [points], False, 255, int(rng.integers(1, 4)))
    if kind == 'warp':
        # Held out from training: smooth spatial displacement, not pixel noise.
        dx = cv2.resize(rng.normal(0, severity * 2, (8, 8)).astype('float32'),
                        (size, size), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(rng.normal(0, severity * 2, (8, 8)).astype('float32'),
                        (size, size), interpolation=cv2.INTER_CUBIC)
        xx, yy = np.meshgrid(np.arange(size, dtype='float32'), np.arange(size, dtype='float32'))
        result = cv2.remap(result, xx + dx, yy + dy, cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT)
    return result, holes


def examples(root, record, clean, seed, evaluation=False):
    ident = record['id']
    clean_path = f"clean/{ident}.png"
    save_png(root / clean_path, clean)
    variants = [('identity', 0)]
    if evaluation:
        variants += [(kind, level) for kind in ('erase', 'extra', 'mixed', 'warp')
                     for level in (1, 2, 3)]
    else:
        variants += [(kind, 1 + stable_seed(f'{ident}:{kind}', seed) % 3)
                     for kind in ('erase', 'extra', 'mixed')]
    rows = []
    for kind, level in variants:
        key = f'{ident}/{kind}_{level}'
        example_seed = stable_seed(key, seed)
        damaged, holes = corrupt(clean, kind, level, example_seed)
        changed = (damaged != clean).astype('uint8') * 255
        source = f'corrupted/{key}.png'
        changed_path = f'changed_masks/{key}.png'
        save_png(root / source, damaged)
        save_png(root / changed_path, changed)
        hole_path = None
        if kind == 'erase':
            hole_path = f'hole_masks/{key}.png'
            save_png(root / hole_path, holes)
        rows.append(dict(record, source=source, clean=clean_path,
                         changed_mask=changed_path, hole_mask=hole_path,
                         corruption=kind, severity=level, corruption_seed=example_seed,
                         unseen_corruption=(kind == 'warp')))
    return rows


def coco_records(args, raw):
    archive = raw / 'coco/annotations_trainval2017.zip'
    download(COCO + '/annotations/annotations_trainval2017.zip', archive)
    records = []
    with zipfile.ZipFile(archive) as z:
        for original, counts in [('train2017', [('train', args.train), ('val', args.val)]),
                                 ('val2017', [('test', args.test)])]:
            data = json.loads(z.read(f'annotations/captions_{original}.json'))
            captions = defaultdict(list)
            for a in sorted(data['annotations'], key=lambda a: a['id']):
                captions[a['image_id']].append(a['caption'])
            images = sorted(data['images'], key=lambda im: im['id'])
            random.Random(args.seed).shuffle(images)
            if sum(n for _, n in counts) > len(images):
                raise ValueError('Requested more images than the official split contains')
            offset = 0
            for split, count in counts:
                for im in images[offset:offset + count]:
                    records.append(dict(id=f"coco_{im['id']:012d}", split=split,
                                        dataset='coco2017', original_split=original,
                                        filename=im['file_name'], coco_image_id=im['id'],
                                        prompt=captions[im['id']][0], captions=captions[im['id']],
                                        license_id=im['license'], flickr_url=im.get('flickr_url'),
                                        download_url=f"{COCO}/{original}/{im['file_name']}"))
                offset += count
            (raw / 'coco/licenses.json').write_text(json.dumps(data['licenses'], indent=2))
    return records


def prepare_coco(args, raw, output):
    records = coco_records(args, raw)
    def process(rec):
        path = raw / 'coco' / rec['original_split'] / rec['filename']
        download(rec['download_url'], path)
        with Image.open(path) as im:
            # Letterbox preserves the whole captioned scene and aspect ratio.
            rgb = ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),
                               (args.size, args.size), method=Image.Resampling.LANCZOS)
        pixels = np.array(rgb)
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        clean = cv2.Canny(gray, 100, 200)
        # Suppress padding seams by extracting within the resized content region.
        with Image.open(path) as im:
            w, h = ImageOps.exif_transpose(im).size
        scale = min(args.size / w, args.size / h)
        nw, nh = round(w * scale), round(h * scale)
        x, y = (args.size - nw) // 2, (args.size - nh) // 2
        clean[:y + 1] = 0
        clean[y + nh - 1:] = 0
        clean[:, :x + 1] = 0
        clean[:, x + nw - 1:] = 0
        target = f"photos/{rec['id']}.png"
        save_png(output / target, pixels)
        return examples(output, dict(rec, target=target, condition_type='canny',
                                     resize='aspect_preserving_letterbox'), clean,
                        args.seed, rec['split'] != 'train')
    by_split = defaultdict(list)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, rows in enumerate(pool.map(process, records), 1):
            by_split[rows[0]['split']].extend(rows)
            if i % 100 == 0 or i == len(records):
                print(f'COCO: {i}/{len(records)} images prepared', flush=True)
    for split, rows in by_split.items():
        write_jsonl(output / f'{split}.jsonl', rows)
    write_jsonl(raw / 'coco/selected_images.jsonl', records)
    return {k: len(v) for k, v in by_split.items()}


def prepare_quickdraw(args, raw, output):
    rows = []
    for category in args.categories.split(','):
        category = category.strip()
        path = raw / 'quickdraw' / f'{category}_{args.sketches_per_category}.jsonl'
        url = QUICKDRAW + urllib.parse.quote(category) + '.ndjson'
        if path.exists():
            drawings = [json.loads(line) for line in path.read_text().splitlines()]
        else:
            drawings = []
            # Bounded streaming avoids downloading huge category archives.
            with urllib.request.urlopen(url, timeout=60) as response:
                for line in response:
                    d = json.loads(line)
                    if d.get('recognized') and len(d['drawing']) >= 2:
                        drawings.append({k: d[k] for k in ('key_id', 'word', 'drawing')})
                    if len(drawings) == args.sketches_per_category:
                        break
            if len(drawings) != args.sketches_per_category:
                raise ValueError(f'Not enough sketches for {category}')
            write_jsonl(path, drawings)
        for d in drawings:
            clean = np.zeros((args.size, args.size), dtype='uint8')
            for stroke in d['drawing']:
                points = np.array(list(zip(stroke[0], stroke[1])), dtype='float32')
                points = np.rint(points / 255 * (args.size - 32) + 16).astype('int32')
                if len(points) == 1:
                    cv2.circle(clean, tuple(points[0]), 1, 255, -1)
                else:
                    cv2.polylines(clean, [points], False, 255, max(1, args.size // 256))
            rec = dict(id=f"quickdraw_{d['key_id']}", dataset='quickdraw',
                       split='external_test', category=category, target=None,
                       condition_type='human_sketch', prompt=f'a photo of a {category}',
                       prompt_source='category_template', license='CC BY 4.0',
                       download_url=url, reference_kind='intact_human_sketch')
            rows.extend(examples(output, rec, clean, args.seed, evaluation=True))
        print(f'QuickDraw: {category}, {len(drawings)} sketches', flush=True)
    write_jsonl(output / 'external_test.jsonl', rows)
    return len(rows)


def preview(output, manifest, filename, limit=6):
    rows = [json.loads(line) for line in (output / manifest).read_text().splitlines()]
    selected = [r for r in rows if r['corruption'] == 'mixed' and r['severity'] == 2][:limit]
    canvas = Image.new('RGB', (4 * 192, len(selected) * 216), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(selected):
        for j, (key, label) in enumerate([('target', 'Photo (if available)'), ('clean', 'Clean / intact'),
                                         ('source', 'Corrupted'), ('changed_mask', 'Changed pixels')]):
            if row.get(key):
                with Image.open(output / row[key]) as im:
                    canvas.paste(im.convert('RGB').resize((192, 192)), (j * 192, i * 216 + 24))
            draw.text((j * 192 + 5, i * 216 + 5), label, fill='black')
    canvas.save(output / filename)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', type=int, default=2000)
    p.add_argument('--val', type=int, default=250)
    p.add_argument('--test', type=int, default=250)
    p.add_argument('--size', type=int, default=512)
    p.add_argument('--seed', type=int, default=342)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--sketches-per-category', type=int, default=100)
    p.add_argument('--categories', default='cat,dog,bicycle,airplane,chair,house')
    p.add_argument('--skip-coco', action='store_true')
    p.add_argument('--skip-quickdraw', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'data/sketch_repair_v1')
    p.add_argument('--raw', type=Path, default=ROOT / 'data/raw')
    args = p.parse_args()
    if min(args.train, args.val, args.test, args.sketches_per_category, args.workers) < 1:
        p.error('Counts and workers must be positive')
    if args.size < 64:
        p.error('size must be at least 64')
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config_path = args.output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        p.error('Output already has a different config; choose a new --output directory')
    config_path.write_text(json.dumps(config, indent=2))
    counts = {}
    if not args.skip_coco:
        counts.update(prepare_coco(args, args.raw, args.output))
        preview(args.output, 'test.jsonl', 'preview_coco.png')
    if not args.skip_quickdraw:
        counts['external_test'] = prepare_quickdraw(args, args.raw, args.output)
        preview(args.output, 'external_test.jsonl', 'preview_sketches.png')
    (args.output / 'summary.json').write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == '__main__':
    main()
