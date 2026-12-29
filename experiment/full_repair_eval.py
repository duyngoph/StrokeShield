"""Score frozen sketch repair models on every variant of each held-out drawing."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from repair import Edges, PromptRepair, pass_model, records, text_bank

METRICS = ["edge_f1", "intact_stroke_recall", "erased_stroke_recall", "extra_stroke_removal"]
MODES = ["raw", "correct", "empty", "mismatched", "image_only"]


def summarize(values):
    arr = np.array(values, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    return float(valid.mean()) if valid.size else None


def load_model(path, device):
    ckpt = torch.load(path/"best.pt", weights_only=True, map_location=device)
    model = PromptRepair().to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt["threshold"]


def write_table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs/sketch_followup"))
    p.add_argument("--data", type=Path, default=Path("data/quickdraw_followup"))
    p.add_argument("--weights", type=Path, default=Path("runs/weights/sd15"))
    p.add_argument("--batch", type=int, default=8)
    return p.parse_args()


def metrics(pred, raw, ref):
    def fraction(hits, total):
        denominator = total.sum((1,2,3))
        return torch.where(denominator > 0, hits.sum((1,2,3)) / denominator, torch.nan)
    fg = pred.sum((1,2,3)) + ref.sum((1,2,3))
    f1 = torch.where(fg > 0, 2*(pred & ref).sum((1,2,3)) / fg, 1.)
    intact = raw & ref
    erased = ~raw & ref
    extra = raw & ~ref
    return torch.stack([f1, fraction(pred & intact, intact), fraction(pred & erased, erased),
                        fraction(~pred & extra, extra)], 1).cpu().tolist()


@torch.inference_mode()
def score(a, rows):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, threshold = load_model(a.runs/"repair", device)
    blind, blind_threshold = load_model(a.runs/"image_only", device)
    index, features, masks = text_bank([r["prompt"] for r in rows], a.weights, a.runs/"repair", device)
    prompts = sorted(set(r["prompt"] for r in rows))
    other = {p: prompts[(j+1) % len(prompts)] for j,p in enumerate(prompts)}
    loader = DataLoader(Edges(rows, index, root=a.data), batch_size=a.batch, num_workers=3)
    scored = []
    start = 0
    for raw, ref, ids in loader:
        batch_rows = rows[start:start+len(raw)]
        start += len(raw)
        x = raw.to(device).float() / 255
        raw = raw.to(device).bool()
        ref = ref.to(device).bool()
        batch_modes = [
            ("raw", None, None, None),
            ("correct", model, ids, threshold),
            ("empty", model, [index[""]]*len(raw), threshold),
            ("mismatched", model, [index[other[r["prompt"]]] for r in batch_rows], threshold),
            ("image_only", blind, [index[""]]*len(raw), blind_threshold),
        ]
        for name, net, indices, cut in batch_modes:
            if net is None:
                pred = raw
            else:
                logits = pass_model(net, x, features[indices].to(device), masks[indices].to(device), device)
                pred = logits.sigmoid() >= cut
            for r, vals in zip(batch_rows, metrics(pred, raw, ref)):
                scored.append(dict(id=r["id"], category=r["category"], corruption=r["corruption"],
                                   severity=r["severity"], mode=name, **dict(zip(METRICS, vals))))
    return scored, other


def aggregate(rows):
    summaries, paired = [], []
    kinds = ["all"] + sorted({r["corruption"] for r in rows})
    rng = np.random.default_rng(342)
    for kind in kinds:
        current = [r for r in rows if kind == "all" or r["corruption"] == kind]
        for name in MODES:
            sub = [r for r in current if r["mode"] == name]
            summaries.append(dict(corruption=kind, mode=name, sources=len({r["id"] for r in sub}),
                                  variants=len(sub), **{m:summarize([r[m] for r in sub]) for m in METRICS}))
        for comparator in ["image_only", "empty", "mismatched", "raw"]:
            by_item = {(r["id"], r["corruption"], r["severity"]):r for r in current
                       if r["mode"] == comparator}
            for m in METRICS:
                diffs = defaultdict(list)
                for r in current:
                    if r["mode"] == "correct":
                        other = by_item[(r["id"], r["corruption"], r["severity"])]
                        diff = r[m] - other[m]
                        if np.isfinite(diff):
                            diffs[r["id"]].append(diff)
                if diffs:
                    avg = np.array([np.mean(x) for x in diffs.values()])
                    samples = rng.choice(avg, (4000, len(avg))).mean(1)
                    lo, hi = np.quantile(samples, [.025, .975])
                    paired.append(dict(corruption=kind, comparison="correct_minus_"+comparator,
                                       metric=m, sources=len(avg), mean_delta=avg.mean(),
                                       low95=lo, high95=hi))
    return summaries, paired


def main():
    a = read_args()
    rows = records(a.data/"test.jsonl")
    scored, other = score(a, rows)
    out = a.runs/"full_repair_eval"
    out.mkdir(parents=True, exist_ok=True)
    summary, paired = aggregate(scored)
    write_table(out/"per_variant.csv", scored)
    write_table(out/"summary.csv", summary)
    write_table(out/"paired.csv", paired)
    (out/"protocol.json").write_text(json.dumps(dict(
        num_sources=len({r["id"] for r in rows}), num_variants=len(rows),
        mismatched_prompt_substitutions=other, metrics=METRICS,
        metric_definitions={
            "edge_f1": "Exact foreground pixel F1 against the intact reference.",
            "intact_stroke_recall": "Fraction of original surviving foreground pixels still present.",
            "erased_stroke_recall": "Fraction of reference foreground absent from the damaged input that was restored.",
            "extra_stroke_removal": "Fraction of foreground present only in the damaged input that was removed."
        },
        means="Unweighted means of per-variant exact pixel metrics; undefined subset metrics omitted.",
        intervals="4000 paired bootstrap replicates over per-drawing mean differences; seed 342.",
        checkpoints="Same frozen thresholds/checkpoints used for the 24 selected generation cases."),indent=2))
    print(json.dumps([r for r in summary if r["corruption"]=="all"], indent=2), flush=True)


if __name__ == "__main__":
    main()
