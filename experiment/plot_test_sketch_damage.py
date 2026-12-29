"""Plot held-out sketch F1 and its paired change from raw input by damage type."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/llava_test_comparison'
METHODS = {'raw': 'Raw input', 'llava': 'LLaVA sketch decoder',
           'vit': 'Prompt ViT (pilot)', 'classical': 'Closing + thinning',
           'published': 'Simo-Serra et al. 2016', 'published_gan': 'Simo-Serra et al. 2018'}
GROUPS = {'all': 'All drawings', 'identity': 'Intact', 'erase': 'Erasure',
          'extra': 'Extra strokes', 'mixed': 'Mixed', 'warp': 'Warp'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=RUN / 'sketch_summary.csv')
    parser.add_argument('--out', type=Path, default=RUN / 'sketch_by_damage.png')
    args = parser.parse_args()
    with args.summary.open() as handle:
        rows = {(r['arm'], r['group']): r for r in csv.DictReader(handle)}
    counts = [int(rows['raw', group]['sources']) for group in GROUPS]
    if sum(counts[1:]) != counts[0] or any(
            int(rows[arm, group]['sources']) != n
            for arm in METHODS for group, n in zip(GROUPS, counts)):
        raise ValueError('The corruption groups must partition the same sources in every method')
    scores = np.array([[float(rows[arm, group]['stroke_f1']) for group in GROUPS] for arm in METHODS])
    gains = scores - scores[0]
    # A symmetric diverging scale gives equal-sized positive and negative gains equal emphasis.
    limit = max(0.25, np.ceil(np.abs(gains).max() * 4) / 4)
    norm = Normalize(-limit, limit)
    cmap = LinearSegmentedColormap.from_list(
        'coral_to_teal', ['#9d342e', '#e9a088', '#f3f3ef', '#89c2bd', '#086467'])
    fig = plt.figure(figsize=(10.6, 6.1), facecolor='white')
    ax = fig.add_axes([.225, .185, .75, .60])
    image = ax.imshow(gains, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
    fig.text(.04, .935, 'Sketch recovery by damage type', fontsize=21, weight='semibold', color='#202c33')
    fig.text(.04, .875, 'Cell values show mean stroke F1 against intact sketches. Higher is better.',
             fontsize=12, color='#39474c')
    ax.set_xticks(range(len(GROUPS)), [f'{name}\n(n = {n:,})' for name, n in zip(GROUPS.values(), counts)],
                  fontsize=10)
    ax.set_yticks(range(len(METHODS)), METHODS.values(), fontsize=11)
    ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, left=False, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in np.arange(.5, len(METHODS), 1):
        ax.axhline(i, lw=1.5, color='white')
    for j in np.arange(.5, len(GROUPS), 1):
        ax.axvline(j, lw=1.5, color='white')
    for i, j in np.ndindex(scores.shape):
        rgb = cmap(norm(gains[i, j]))[:3]
        luminance = np.dot(rgb, [.2126, .7152, .0722])
        ax.text(j, i, f'{scores[i,j]:.3f}', ha='center', va='center', fontsize=12,
                color='#fff' if luminance < .48 else '#172629')
    bar = fig.colorbar(image, cax=fig.add_axes([.46, .095, .48, .027]), orientation='horizontal')
    ticks = np.linspace(-limit, limit, 5)
    bar.set_ticks(ticks, labels=[f'{t:+.2f}' if t else '0' for t in ticks])
    bar.ax.tick_params(length=0, pad=4, labelsize=9)
    bar.outline.set_visible(False)
    fig.text(.04, .090, 'Color shows F1 change from raw input', fontsize=11, color='#39474c')
    fig.savefig(args.out, dpi=240, facecolor='white',
                metadata={'Title': 'Held-out QuickDraw sketch recovery by damage type'})
    plt.close(fig)


if __name__ == '__main__':
    main()
