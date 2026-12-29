"""Render 13 prespecified validation sketches using the selected LLaVA repair checkpoint."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from blind_review import font
from compact_dataset import EVAL_VARIANTS, open_db
from train_llava_repair import ROOT, OneView, SketchDecoder, decode, file_sha256, write_json


def select_sources(dataset):
    """Assign different categories to variants, then pick one ID per cell by hash."""
    seed = dataset.base.seed

    def rank(value):
        return sha256(f'llava-panel-v1/{seed}/{value}'.encode()).digest()

    categories = sorted(dataset.categories, key=lambda name: rank('category/' + name))
    if dataset.base.split != 'val' or len(categories) < len(EVAL_VARIANTS):
        raise ValueError('Panel selection requires at least 13 validation categories')
    selected = {}
    with closing(open_db(dataset.base.db)) as connection:
        for idx, key, category in connection.execute("SELECT idx, key_id, category FROM sketches WHERE split='val'"):
            variant = dataset.variant_offsets[idx]
            if category != categories[variant]:
                continue
            candidate = (rank('source/' + key), idx)
            if variant not in selected or candidate < selected[variant]:
                selected[variant] = candidate
    if len(selected) != len(EVAL_VARIANTS):
        raise ValueError('Could not find one distinct category and source for every validation variant')
    return [selected[k][1] for k in range(len(EVAL_VARIANTS))]


def describe(dataset, indices):
    return [dataset.base.metadata(idx * len(EVAL_VARIANTS) + dataset.variant_offsets[idx])
            for idx in indices]


def stroke_f1(predicted, target):
    predicted, target = predicted.bool(), target.bool()
    total = int(predicted.sum() + target.sum())
    return 2 * int((predicted & target).sum()) / total if total else 1.0


def write_panel(path, records, triplets):
    tile, margin, gap, gutter = 192, 24, 8, 32
    card = 3 * tile + 2 * gap
    row_height = tile + 76
    canvas = Image.new('RGB', (margin * 2 + card * 2 + gutter,
                               96 + row_height * ((len(records) + 1) // 2)), '#f5f5f3')
    draw = ImageDraw.Draw(canvas)
    title, heading, body = font(27, True), font(18, True), font(15)
    draw.text((margin, 15), 'LLaVA sketch repair on held-out validation drawings', font=title, fill='#171a1d')
    draw.text((margin, 54), 'One source per corruption and severity. Stroke F1 is measured against the intact drawing.',
              font=body, fill='#404649')
    for i, (record, images) in enumerate(zip(records, triplets, strict=True)):
        left = margin + (i % 2) * (card + gutter)
        top = 93 + (i // 2) * row_height
        variant = record['corruption'].capitalize()
        if record['severity']:
            variant += f", severity {record['severity']}"
        draw.text((left, top), f"{record['category'].capitalize()}  ·  {variant}", fill='#171a1d', font=heading)
        labels = (f"Damaged   F1 {record['damaged_f1']:.3f}",
                  f"Repaired   F1 {record['repaired_f1']:.3f}", 'Intact reference')
        for j, (label, ink) in enumerate(zip(labels, images, strict=True)):
            x = left + j * (tile + gap)
            draw.text((x, top + 28), label, font=body, fill='#404649')
            pixels = (255 - ink.squeeze(0).numpy()).astype('uint8')
            image = Image.fromarray(pixels).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, top + 50))
    tmp = path.with_suffix('.partial')
    canvas.save(tmp, format='PNG')
    tmp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'runs/llava_repair_80_10_10')
    parser.add_argument('--db', type=Path, default=ROOT / 'data/quickdraw_80_10_10/sketches.sqlite3')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--selection-only', action='store_true', help='Print IDs using the prespecified data seed 342.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.selection_only:
        val = OneView(args.db, 'val', 256, 342)
        print(json.dumps(describe(val, select_sources(val)), indent=2))
        return
    from llava_features import MODEL_ID, REVISION, FrozenLlavaEncoder

    checkpoint_path = args.run / 'best.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    recipe = checkpoint['recipe']
    if file_sha256(args.db) != recipe['db_sha256']:
        raise ValueError('Database fingerprint differs from the training checkpoint')
    val = OneView(args.db, 'val', recipe['size'], recipe['seed'])
    indices = select_sources(val)
    records = describe(val, indices)
    device = torch.device(args.device)
    encoder = FrozenLlavaEncoder(recipe['weights'], device, vision_size=recipe['vision_size'])
    model = SketchDecoder(encoder.hidden_size).to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint['decoder'])
    triplets = []
    for start in range(0, len(indices), 4):
        inputs, targets, prompts, _ = zip(*(val[i] for i in indices[start:start + 4]))
        raw = torch.stack(inputs)
        features = encoder.encode(raw, list(prompts))
        x = raw.to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255
        prediction = (decode(model, x, features, device).sigmoid() >= checkpoint['threshold']).byte().cpu() * 255
        for offset, (damaged, repaired, intact) in enumerate(zip(inputs, prediction, targets, strict=True)):
            records[start + offset].update(damaged_f1=stroke_f1(damaged, intact), repaired_f1=stroke_f1(repaired, intact))
            triplets.append((damaged, repaired, intact))
    image = args.run / 'validation_panel.png'
    write_panel(image, records, triplets)
    write_json(args.run / 'validation_panel.json', dict(
        split='val', selection='Category and source IDs ranked by SHA-256 before scoring; one category per variant.',
        seed=recipe['seed'], decoder_size=recipe['size'], vision_size=recipe['vision_size'],
        epoch=checkpoint['epoch'], threshold=checkpoint['threshold'], db_sha256=recipe['db_sha256'],
        checkpoint_sha256=file_sha256(checkpoint_path), backbone=MODEL_ID, backbone_revision=REVISION,
        panel_sha256=file_sha256(image), sources=records))
    print(f'Wrote {image} and its source manifest with {len(records)} validation triplets.')


if __name__ == '__main__':
    main()
