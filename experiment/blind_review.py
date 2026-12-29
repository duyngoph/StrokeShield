"""Prepare randomized blinded pages, an empty CSV ballot, and a separate key."""

import argparse
import csv
import hashlib
import itertools
import json
import random
import textwrap
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ARMS = ('raw', 'proposed', 'published')
LETTERS = 'ABC'


def font(size, bold=False):
    return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)


def letter_orders(cases, seed):
    # Balance display positions within each domain in six-case blocks.
    rng = random.Random(seed)
    by_domain = defaultdict(list)
    for case in cases:
        by_domain[case['dataset']].append(case)
    order = {}
    for domain in sorted(by_domain):
        group = by_domain[domain]
        choices = []
        while len(choices) < len(group):
            cycle = list(itertools.permutations(ARMS))
            rng.shuffle(cycle)
            choices.extend(cycle)
        for case, arms in zip(group, choices):
            order[case['case_id']] = arms
    return order


def thumbnail(path, size):
    with Image.open(path) as img:
        return ImageOps.contain(img.convert('RGB'), (size, size), method=Image.Resampling.LANCZOS)


def make_page(case, page_id, order, root, images):
    canvas = Image.new('RGB', (1600, 920), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 16), f'Image quality review  /  {page_id}', font=font(29, True), fill='#172b36')
    draw.text((24, 67), 'Score each image from 1 (poor) to 5 (excellent). Ties are allowed.', font=font(22), fill='#182d38')
    draw.text((24, 101), 'Consider visible artifacts, coherence, and fit to the prompt and intended drawing.', font=font(20), fill='#182d38')
    draw.text((24, 160), 'PROMPT', font=font(16, True), fill='#324e5c')
    prompt_lines = textwrap.wrap(case['prompt'], width=79)
    draw.multiline_text((24, 191), '\n'.join(prompt_lines), font=font(24), fill='#182d38', spacing=5)
    draw.text((1326, 55), 'Intact reference drawing', font=font(16), fill='#324e5c')
    canvas.paste(thumbnail(root / case['clean'], 174), (1344, 81))
    for i, arm in enumerate(order):
        x = 24 + 524*i
        draw.text((x, 287), LETTERS[i], font=font(35, True), fill='#172b36')
        canvas.paste(thumbnail(images / arm / f"{case['case_id']}.png", 500), (x, 350))
        draw.text((x, 866), 'Score  ______', font=font(21), fill='#182d38')
    return canvas


def writerow_file(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, default=Path('runs/cases.jsonl'))
    p.add_argument('--dataset', type=Path, default=Path('data/sketch_repair_v1'))
    p.add_argument('--images', type=Path, default=Path('runs/generation'))
    p.add_argument('--out', type=Path, default=Path('runs/comparison/review'))
    p.add_argument('--seed', type=int, default=9302)
    args = p.parse_args()
    cases = [json.loads(line) for line in args.cases.read_text().splitlines()]
    if not cases or len({r['case_id'] for r in cases}) != len(cases):
        raise ValueError('Expected distinct, nonempty case IDs.')
    omitted = {}
    for case in cases:
        filtered = []
        for method in ARMS:
            path = args.images / method / f"{case['case_id']}.png"
            if not path.is_file():
                raise FileNotFoundError(path)
            metadata = json.loads(path.with_suffix('.json').read_text())
            if metadata['safety_flag']:
                filtered.append(method)
        if filtered:
            omitted[case['case_id']] = filtered
    cases = [case for case in cases if case['case_id'] not in omitted]
    if not cases:
        raise ValueError('All matched cases were safety filtered.')
    order = letter_orders(cases, args.seed)
    random.Random(args.seed + 1).shuffle(cases)
    args.out.mkdir(parents=True, exist_ok=True)
    pages, ballot, key = [], [], []
    for number, case in enumerate(cases, 1):
        page_id = f'{number:02d}'
        arms = order[case['case_id']]
        pages.append(make_page(case, page_id, arms, args.dataset, args.images))
        ballot.append(dict(page=page_id, A_score='', B_score='', C_score='', notes=''))
        key.append(dict(page=page_id, case_id=case['case_id'], dataset=case['dataset'],
                        A=arms[0], B=arms[1], C=arms[2]))
    pdf = args.out / 'review.pdf'
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=160, quality=92)
    ballot_path = args.out / 'blank_ballot.csv'
    # This filename is explicitly a blank template. Save completed ballots separately.
    writerow_file(ballot_path, ballot)
    writerow_file(args.out / 'answer_key.csv', key)
    hashes = {filename: hashlib.sha256((args.out / filename).read_bytes()).hexdigest()
              for filename in ('review.pdf', 'blank_ballot.csv', 'answer_key.csv')}
    (args.out / 'metadata.json').write_text(json.dumps(dict(seed=args.seed, cases=len(cases),
        omitted_due_to_safety_filter=omitted, sha256=hashes), indent=2))
    print(f'Created {len(pages)} blinded pages and the matching ballot and key in {args.out}')


if __name__ == '__main__':
    main()
