"""Show side-by-side conditions and generations from prespecified held-out examples."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from blind_review import font
from compact_dataset import EVAL_VARIANTS
from photo_cases import manifest
from train_llava_repair import ROOT, write_json


METHODS = [('raw','Vanilla ControlNet'), ('llava','LLaVA decoder'), ('vit','Pilot ViT repair'),
           ('published','Simo-Serra 2016'), ('published_gan','Simo-Serra 2018'),
           ('classical','Classical repair'), ('clean','Intact input')]


def draw_case(run, row):
    width, tile, gap = 1584, 208, 12
    canvas = Image.new('RGB', (width, 660), '#f6f5f1')
    draw = ImageDraw.Draw(canvas)
    kind = row['corruption']
    title = f"{row['category'].capitalize()}   ·   {kind}" + (f"   ·   severity {row['severity']}" if row['severity'] else '')
    draw.text((28, 19), title, font=font(30, True), fill='#131f23')
    draw.text((28, 63), row['prompt'], font=font(18), fill='#31404b')
    draw.text((28, 112), 'Sketch supplied to ControlNet', font=font(19, True), fill='#20323c')
    draw.text((28, 390), 'Generated image', font=font(19, True), fill='#20323c')
    for i, (arm, label) in enumerate(METHODS):
        x = 28 + (tile + gap) * i
        draw.text((x, 152), label, font=font(16, True), fill='#14262c')
        name = row['case_id'] + '.png'
        with Image.open(run/'conditions'/arm/name) as cond:
            sketch = ImageOps.invert(cond.convert('L')).resize((tile,tile), Image.Resampling.LANCZOS)
            canvas.paste(sketch, (x, 176))
        with Image.open(run/'generation'/arm/name) as image:
            canvas.paste(image.convert('RGB').resize((tile,tile), Image.Resampling.LANCZOS), (x, 423))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run = ROOT/'runs/llava_test_comparison'
    parser.add_argument('--run', type=Path, default=run)
    parser.add_argument('--cases', type=Path, help='Defaults to panel.jsonl under --run')
    parser.add_argument('--metrics', type=Path, help='Defaults to generation_metrics_<manifest stem> under --run')
    args = parser.parse_args()
    args.cases = args.cases or args.run/'panel.jsonl'
    args.metrics = args.metrics or args.run/('generation_metrics_' + args.cases.stem)
    protocol = json.loads((args.metrics/'protocol.json').read_text())
    if protocol['case_manifest_sha256'] != hashlib.sha256(args.cases.read_bytes()).hexdigest():
        raise ValueError('The gallery and scoring manifests differ')
    excluded = {r['case_id'] for r in protocol['excluded']}
    cases = [r for r in manifest(args.cases) if r['case_id'] not in excluded]
    pages, selected = [], []
    for kind, level in EVAL_VARIANTS:
        candidates = [r for r in cases if r['corruption']==kind and r['severity']==level]
        if not candidates:
            continue
        row = min(candidates, key=lambda r: hashlib.sha256(('test-gallery-v1/'+r['id']).encode()).digest())
        selected.append(row)
        page = draw_case(args.run, row)
        pages.append(page)
        if (kind, level)==('mixed',2):
            page.save(args.metrics/'example_mixed.jpg', quality=92)
    if not pages:
        raise ValueError('No complete examples to display')
    pages[0].save(args.metrics/'visual_comparison.pdf', save_all=True, append_images=pages[1:], resolution=145.)
    write_json(args.metrics/'visual_examples.json', dict(
        selection='Smallest SHA-256 of test-gallery-v1/source ID within each eligible damage cell.',
        sources=[r['id'] for r in selected], methods=[a for a, _ in METHODS]))


if __name__ == '__main__':
    main()
