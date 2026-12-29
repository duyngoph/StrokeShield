"""Write the final report from complete full-test scoring and gallery artifacts."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


RUN = Path(__file__).resolve().parents[1] / 'runs/llava_test_comparison'
NAMES = {'raw': 'Vanilla ControlNet', 'llava': 'LLaVA sketch decoder', 'vit': 'Pilot ViT',
         'classical': 'Closing and thinning', 'published': 'Sketch Simplification (2016)',
         'published_gan': 'Mastering Sketching (2018)', 'clean': 'Intact reference'}
METRICS = {'lpips_to_clean_render': 'Render LPIPS ↓', 'image_cosine_to_clean_render': 'Image CLIP ↑',
           'prompt_cosine': 'Prompt CLIP ↑', 'generated_contour_f1': 'Contour F1 ↑',
           'clean_contour_recall': 'Contour recall ↑', 'predicted_aesthetics': 'Predicted aesthetics ↑'}
FID, KID = 'fid_to_clean_renders', 'kid_to_disjoint_clean_renders'
DAMAGE_FAMILIES = {'identity': 'Intact', 'erase': 'Erased strokes', 'extra': 'Extra strokes',
                   'mixed': 'Mixed damage', 'warp': 'Warped strokes'}


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def read_csv(path):
    with path.open(newline='') as handle:
        yield from csv.DictReader(handle)


def read_manifest(path, digest, expected):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == digest, f'Cohort digest mismatch for {path}')
    rows = [json.loads(line) for line in blob.splitlines()]
    cases = {row['id']: row for row in rows}
    require(len(rows) == len(cases) == expected, f'Wrong source count for {path}')
    require(all(r['case_id'] == r['id'] and r['split'] == 'test' for r in rows), f'Wrong split in {path}')
    return cases


def scores(folder, cases, digest):
    protocol = json.loads((folder/'protocol.json').read_text())
    require(protocol['case_manifest_sha256'] == digest and protocol['scheduled_sources'] == len(cases),
            f'Scoring manifest mismatch for {folder}')
    require(set(protocol['arms']) == set(NAMES) and len(protocol['arms']) == len(NAMES),
            f'Wrong generation methods in {folder}')
    excluded = {r['case_id']: frozenset(r['flagged_methods']) for r in protocol['excluded']}
    require(len(excluded) == len(protocol['excluded']) and excluded.keys() <= cases.keys()
            and all(arms and arms <= NAMES.keys() for arms in excluded.values()), 'Invalid exclusions')
    eligible = cases.keys() - excluded.keys()
    require(protocol['matched_sources'] == len(eligible) and len(eligible) >= 4, 'Incorrect jointly scored case count')
    summary_rows = list(read_csv(folder/'summary.csv'))
    summary = {r['method']: r for r in summary_rows}
    require(set(summary) == set(NAMES) and len(summary_rows) == len(NAMES), 'Incomplete summaries')
    seen = {arm: set() for arm in NAMES}
    totals = {arm: Counter() for arm in NAMES}
    family_scores = defaultdict(Counter)
    for row in read_csv(folder/'per_source.csv'):
        key, arm = row['case_id'], row['method']
        require(arm in NAMES and key in eligible and key not in seen[arm], f'Unexpected score {key}/{arm}')
        require(all(row[k] == str(cases[key][k]) for k in ('category','corruption','severity')),
                f'Case metadata mismatch for {key}')
        seen[arm].add(key)
        for metric in METRICS:
            totals[arm][metric] += float(row[metric])
        if arm in ('raw', 'llava'):
            family = row['corruption']
            require(family in DAMAGE_FAMILIES, f'Unknown damage family for {key}')
            group = family_scores[family, arm]
            group['sources'] += 1
            group['lpips'] += float(row['lpips_to_clean_render'])
            group['contour_f1'] += float(row['generated_contour_f1'])
    for arm, row in summary.items():
        require(seen[arm] == eligible and int(row['sources']) == len(eligible), f'Incomplete {arm} results')
        require(all(math.isfinite(float(row[m])) and
                    math.isclose(totals[arm][m] / len(eligible), float(row[m]), abs_tol=1e-7)
                    for m in METRICS), f'Per-source means disagree with {arm} summary')
        require(all(math.isfinite(float(row[m])) for m in (FID, KID)), f'Invalid distribution metrics for {arm}')
    return summary, excluded, family_scores


def table(headers, rows):
    return '\n'.join('| ' + ' | '.join(cells) + ' |' for cells in
                     [headers, ['---'] * len(headers), *rows])


def damage_results(groups):
    rows, changes = [], {}
    for family, name in DAMAGE_FAMILIES.items():
        raw, llava = groups[family, 'raw'], groups[family, 'llava']
        n = raw['sources']
        require(n == llava['sources'], f'Unpaired damage group {family}')
        if not n:
            rows.append([name, '0', *(['—'] * 5)])
            continue
        vanilla_lpips = raw['lpips'] / n
        repaired_lpips = llava['lpips'] / n
        delta = repaired_lpips - vanilla_lpips
        changes[family] = round(delta, 4)
        rows.append([name, f'{n:,}', f'{vanilla_lpips:.4f}', f'{repaired_lpips:.4f}', f'{delta:+.4f}',
                     f"{raw['contour_f1']/n:.4f}", f"{llava['contour_f1']/n:.4f}"])

    damaged = {k: v for k, v in changes.items() if k != 'identity'}
    if damaged and min(damaged.values()) < 0:
        lowest = min(damaged.values())
        leaders = ', '.join(DAMAGE_FAMILIES[k].lower() for k in damaged if damaged[k] == lowest)
        finding = f'The largest observed mean LPIPS reduction among damaged inputs was {abs(lowest):.4f} ({leaders}).'
    elif damaged:
        finding = 'None of the damaged groups showed a reduction in mean LPIPS at the displayed precision.'
    else:
        finding = 'All damaged inputs were excluded from the matched image comparison.'
    intact = changes.get('identity')
    if intact is None:
        effect = 'All intact inputs were excluded from the matched image comparison.'
    elif intact == 0:
        effect = 'On intact inputs, the change in mean LPIPS rounded to zero.'
    else:
        direction = 'increased' if intact > 0 else 'decreased'
        effect = f'On intact inputs, sketch repair {direction} mean LPIPS by {abs(intact):.4f}.'
    return table(['Sketch input', 'Matched drawings', 'Vanilla LPIPS ↓', 'LLaVA LPIPS ↓', 'LPIPS difference',
                  'Vanilla contour F1 ↑', 'LLaVA contour F1 ↑'], rows), f'{finding} {effect}'


def generate(run):
    cohort = json.loads((run/'test_cohort.json').read_text())
    full = read_manifest(run/'test_cases.jsonl', cohort['test_cases_sha256'], 10400)
    panel = read_manifest(run/'panel.jsonl', cohort['panel_sha256'], 260)
    require(all(full.get(k) == v for k, v in panel.items()), 'Panel must be nested in the full test manifest')
    folder = run/'generation_metrics_test_cases'
    measured, excluded, family_scores = scores(folder, full, cohort['test_cases_sha256'])
    prior, prior_excluded, _ = scores(run/'generation_metrics_panel', panel, cohort['panel_sha256'])
    require({k: v for k, v in excluded.items() if k in panel} == prior_excluded, 'Panel exclusions changed')
    n = len(full) - len(excluded)
    n_prior = len(panel) - len(prior_excluded)
    gallery = json.loads((folder/'visual_examples.json').read_text())
    selected = {}
    for key in full.keys() - excluded.keys():
        damage = (full[key]['corruption'], full[key]['severity'])
        rank = (hashlib.sha256(('test-gallery-v1/' + key).encode()).digest(), key)
        if damage not in selected or rank < selected[damage]:
            selected[damage] = rank
    require(gallery['sources'] == [selected[tuple(cell)][1] for cell in cohort['variants'] if tuple(cell) in selected]
            and set(gallery['methods']) == NAMES.keys(), 'Gallery selection differs from the full test protocol')
    with (folder/'visual_comparison.pdf').open('rb') as pdf:
        require(pdf.read(5) == b'%PDF-', 'Missing full-set gallery PDF')
    sketch_rows = [r for r in read_csv(run/'sketch_summary.csv') if r['group'] == 'all']
    sketch = {r['arm']: r for r in sketch_rows}
    arms = [a for a in NAMES if a != 'clean']
    require(set(sketch) == set(arms) and len(sketch_rows) == len(arms)
            and all(int(r['sources']) == len(full) for r in sketch_rows), 'Incomplete full-set sketch comparison')
    sketch_ids = {a: set() for a in arms}
    for r in read_csv(run/'sketch_per_source.csv'):
        key, arm = r['case_id'], r['arm']
        require(arm in sketch_ids and key in full and key not in sketch_ids[arm],
                f'Invalid sketch result for {key}/{arm}')
        sketch_ids[arm].add(key)
    require(all(ids == full.keys() for ids in sketch_ids.values()), 'Incomplete source-level sketch comparison')
    pairs = list(read_csv(folder/'paired.csv'))
    comparators = [a for a in arms if a != 'llava']
    expected = {('llava_minus_' + a, m) for a in comparators for m in METRICS}
    require({(r['comparison'], r['metric']) for r in pairs} == expected and len(pairs) == len(expected),
            'Missing or duplicate paired intervals')
    interval_rows = []
    intervals = {}
    for r in pairs:
        comparator = r['comparison'].removeprefix('llava_minus_')
        metric = r['metric']
        delta, lo, hi = (float(r[k]) for k in ('difference', 'low95', 'high95'))
        require(int(r['sources']) == n and math.isfinite(lo) and math.isfinite(hi) and lo <= hi and
                math.isclose(delta, float(measured['llava'][metric]) - float(measured[comparator][metric]),
                             abs_tol=1e-7), f'Invalid {metric} comparison')
        intervals[comparator, metric] = f'{delta:+.4f} [{lo:+.4f}, {hi:+.4f}]'
        if comparator == 'raw':
            direction = 'includes zero' if lo <= 0 <= hi else ('lower with LLaVA' if hi < 0 else 'higher with LLaVA')
            interval_rows.append([METRICS[metric], f'{delta:+.4f}', f'{lo:+.4f} to {hi:+.4f}', direction])
    columns = list(METRICS) + [FID, KID]
    image_rows = [[name] + [f'{float(measured[a][m]):.5f}' if m == KID else
                            f'{float(measured[a][m]):.2f}' if m == FID else f'{float(measured[a][m]):.4f}'
                            for m in columns] for a, name in NAMES.items()]
    sketch_metrics = ['stroke_f1','stroke_f1_tol2','lpips','added_ink_removal','missing_ink_recall','surviving_ink_retention']
    sketch_table = [[NAMES[a]] + [f'{float(sketch[a][m]):.4f}' for m in sketch_metrics] for a in arms]
    previous = [[label, f'{count:,}'] + [f'{float(s[a][m]):.4f}' for m in
                ('lpips_to_clean_render','generated_contour_f1') for a in ('raw','llava')]
                for label, count, s in [('Full test', n, measured), ('Original 260 panel', n_prior, prior)]]
    lines = ['# Full held-out ControlNet comparison',
             f'The run covered all {len(full):,} test drawings in seven settings ({len(full)*7:,} outputs). '
             f'The image comparisons include {n:,} matched drawings after joint safety filtering excluded '
             f'{len(excluded):,} sources. Sketch metrics use all {len(full):,} drawings.',
             '## Generated images',
             'The paired reference is the frozen ControlNet render from the intact sketch with the same caption '
             'and initial noise. QuickDraw provides an intact drawing and has no paired source photograph. '
             'FID uses the intact-conditioned synthetic collection. KID averages two source-disjoint folds '
             'and can have a negative finite-sample estimate.',
             table(['Condition', *METRICS.values(), 'FID ↓', 'KID ↓'], image_rows),
             '## LLaVA compared with vanilla ControlNet',
             'Differences are LLaVA minus vanilla. The percentile intervals use paired resampling by drawing.',
             table(['Metric','Difference','95% interval','Interval direction'], interval_rows),
             '## Generated images by type of sketch damage',
             'Each mean gives equal weight to each matched drawing and pools the three severities of each damage type. '
             'The LPIPS difference is LLaVA minus vanilla. A negative value indicates a closer match to the intact-conditioned render.',
             *damage_results(family_scores),
             '## LLaVA compared with other repair methods',
             'Each entry is the mean paired difference (LLaVA minus the listed method) with its 95% interval. '
             'Lower LPIPS means a closer match to the intact-conditioned render. Higher contour F1 means '
             'generated image edges match the intact drawing more closely.',
             table(['Comparator', 'Render LPIPS difference [95% interval]', 'Contour F1 difference [95% interval]'],
                   [[NAMES[a], intervals[a, 'lpips_to_clean_render'], intervals[a, 'generated_contour_f1']]
                    for a in comparators if a != 'raw']),
             '## Sketch recovery',
             table(['Condition','Stroke F1 ↑','F1 within 2 px ↑','Sketch LPIPS ↓','Extra ink removed ↑',
                    'Missing ink recovered ↑','Surviving ink kept ↑'], sketch_table),
             '## Comparison with the earlier panel',
             'The 260-drawing panel is a subset of the full test set. Scored counts reflect joint safety exclusions.',
             table(['Cohort','Scored','Vanilla LPIPS ↓','LLaVA LPIPS ↓','Vanilla contour F1 ↑',
                    'LLaVA contour F1 ↑'], previous),
             '[Full source scores](per_source.csv) · [Protocol and exclusions](protocol.json) · '
             '[All paired intervals](paired.csv) · [Visual comparisons](visual_comparison.pdf) · '
             '[Sketch metrics by damage](../sketch_summary.csv) · [Sketch paired intervals](../sketch_paired.csv) · '
             '[Sketch figure](../sketch_by_damage.png) · [Original panel](../generation_metrics_panel/summary.csv)']
    dest = folder/'REPORT.md'
    tmp = dest.with_suffix('.md.tmp')
    tmp.write_text('\n\n'.join(lines) + '\n')
    tmp.replace(dest)
    print(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    generate(parser.parse_args().run)
