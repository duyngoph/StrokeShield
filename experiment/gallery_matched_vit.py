"""Build the matched ViT gallery from the completed eight-method test results."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from blind_review import font, thumbnail
from report_full_test import DAMAGE_FAMILIES, read_manifest


RUNS = Path(__file__).resolve().parents[1] / 'runs'
METHODS = [('raw', 'Direct sketch input'), ('vit_matched', 'Matched ViT repair'),
           ('llava', 'LLaVA sketch decoder'), ('clean', 'Intact reference')]


def draw_page(baseline, matched, kind, severity, scheduled, eligible):
    tile, margin, gap = 304, 28, 16
    page = Image.new('RGB', (margin*2 + tile*4 + gap*3, 848), '#f6f5f1')
    draw = ImageDraw.Draw(page)
    title = DAMAGE_FAMILIES[kind] + (f' · severity {severity}' if severity else '')
    draw.text((margin, 16), title, font=font(27, True), fill='#13282c')
    count = f'{len(eligible):,} of {scheduled:,} drawings eligible across all eight conditions'
    draw.text((page.width-margin, 23), count, anchor='ra', font=font(16), fill='#314b50')
    if not eligible:
        draw.text((margin, 88), 'No jointly eligible example in this group.', font=font(21), fill='#13282c')
        return page

    row = min(eligible, key=lambda r: hashlib.sha256(('test-gallery-v1/' + r['id']).encode()).digest())
    key = row['case_id']
    draw.text((margin, 57), row['prompt'], font=font(22), fill='#13282c')
    draw.text((margin, 102), 'Sketch supplied to ControlNet', font=font(18, True), fill='#314b50')
    draw.text((margin, 491), 'Generated image', font=font(18, True), fill='#314b50')
    draw.text((margin, 821), f"{key}   ·   seed {row['generation_seed']}", font=font(15), fill='#314b50')
    for index, (arm, label) in enumerate(METHODS):
        x = margin + index*(tile+gap)
        run = matched if arm == 'vit_matched' else baseline
        image = run/'generation'/arm/(key + '.png')
        condition = run/'conditions'/arm/image.name
        record = json.loads(image.with_suffix('.json').read_text())
        spec = record['settings']
        if ((spec['case_id'], spec['arm'], spec['seed'], spec['prompt']) !=
                (key, arm, row['generation_seed'], row['prompt']) or record['safety_flag'] is not False or
                record['png_sha256'] != hashlib.sha256(image.read_bytes()).hexdigest() or
                spec['condition_sha256'] != hashlib.sha256(condition.read_bytes()).hexdigest()):
            raise ValueError(f'Image or condition disagrees with test record for {key}/{arm}')
        draw.text((x, 143), label, font=font(18, True), fill='#13282c')
        sketch = ImageOps.invert(thumbnail(condition, tile).convert('L'))
        page.paste(sketch, (x, 173))
        page.paste(thumbnail(image, tile), (x, 515))
    return page


def make_gallery(baseline, matched, output):
    cohort = json.loads((baseline/'test_cohort.json').read_text())
    protocol = json.loads((matched/'image_metrics/protocol.json').read_text())
    cases = read_manifest(baseline/'test_cases.jsonl', cohort['test_cases_sha256'], cohort['test_sources'])
    excluded = protocol['flags']
    arms = set(protocol['arms'])
    if (protocol['case_manifest_sha256'] != cohort['test_cases_sha256'] or
            arms != {'raw','llava','vit','classical','published','published_gan','clean','vit_matched'} or
            not set(excluded) <= cases.keys() or any(not flags or not set(flags) <= arms for flags in excluded.values()) or
            protocol['scheduled'] != len(cases) or protocol['matched'] != len(cases)-len(excluded)):
        raise ValueError('Gallery cohort or joint safety exclusions disagree with the scored test')
    pages = []
    for kind, severity in cohort['variants']:
        group = [r for r in cases.values() if (r['corruption'], r['severity']) == (kind, severity)]
        eligible = [r for r in group if r['case_id'] not in excluded]
        pages.append(draw_page(baseline, matched, kind, severity, len(group), eligible))
    temporary = output.with_suffix('.pdf.partial')
    pages[0].save(temporary, format='PDF', save_all=True, append_images=pages[1:], resolution=150, quality=92)
    temporary.replace(output)
    print(f'{len(pages)} pages written to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=RUNS/'llava_test_comparison')
    parser.add_argument('--matched', type=Path, default=RUNS/'vit_matched_test')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    make_gallery(args.baseline, args.matched, args.out or args.matched/'visual_comparison.pdf')
