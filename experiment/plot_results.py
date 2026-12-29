"""Show per-source variability alongside the averages for the human sketch experiment."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    with args.results.open() as f:
        rows = {(r['case_id'],r['method']):r for r in csv.DictReader(f)}
    ids = sorted({key[0] for key in rows})
    methods = ('raw', 'proposed', 'published')
    labels = ('Damaged\ninput', 'Proposed\nrepair', 'Published\ncleanup')
    metrics = [('repair_f1','Sketch recovery','Exact ink F1'),
               ('generated_bf3','Image structure','Contour F1 (3 px)'),
               ('clip_cosine','Prompt alignment','CLIP cosine similarity'),
               ('aesthetic_score','Image aesthetics','LAION predicted score')]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.9), layout='constrained')
    for ax,(key,title,ylab) in zip(axes,metrics):
        values=np.array([[float(rows[i,m][key]) for m in methods] for i in ids])
        valid=np.isfinite(values).all(axis=1)
        ax.plot([0,1,2],values[valid].T,color='#9ba8ac',lw=.8,alpha=.5)
        means=values[valid].mean(axis=0)
        ax.plot([0,1,2],means,color='#146464',lw=2.3,marker='o',ms=6)
        ax.set(xticks=[0,1,2],xticklabels=labels,xlim=(-.16,2.16),ylabel=ylab)
        ax.set_title(f'{title}\n(n = {valid.sum()})',fontsize=12,loc='left')
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Held-out human sketches  •  each gray line is one drawing, teal is the mean',
                 fontsize=13)
    fig.savefig(args.output,dpi=190)
    plt.close(fig)


if __name__=='__main__':
    main()
