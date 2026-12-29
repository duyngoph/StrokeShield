"""Paired comparisons of repair accuracy, generated structure and text alignment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

METHODS = ("raw", "proposed", "published")
LABELS = {"raw": "Corrupted input", "proposed": "Prompt-guided repair",
          "published": "Published sketch cleanup"}
METRICS = ("repair_f1", "repair_bf2", "missing_recall", "intact_recall", "extra_removed",
           "generated_bf3", "generated_ref_recall3", "clip_cosine", "aesthetic_score")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write empty results")
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_gray(path):
    with Image.open(path) as im:
        return np.array(im.convert("L"))


def ratio(n, d):
    return float(n / d) if d else np.nan


def nearby(ink, radius):
    if radius == 0:
        return ink
    if not ink.any():
        return np.zeros_like(ink)
    return cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= radius


def boundary(pred, ref, radius):
    # Many-to-one proximity, not the one-to-one BSDS benchmark metric.
    hits_p = np.count_nonzero(pred & nearby(ref, radius))
    hits_r = np.count_nonzero(ref & nearby(pred, radius))
    precision = ratio(hits_p, pred.sum()) if pred.any() else float(not ref.any())
    recall = ratio(hits_r, ref.sum()) if ref.any() else float(not pred.any())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0., recall


def subset_recall(pred, region):
    return ratio(np.count_nonzero(pred & region), region.sum())


def mean(values):
    valid = [n for n in values if np.isfinite(n)]
    return np.mean(valid) if valid else np.nan


def summarize(rows, out):
    groups = ["all"] + sorted({r["dataset"] for r in rows}) + sorted({r["corruption"] for r in rows})
    summary, paired = [], []
    rng = np.random.default_rng(342)
    for group in groups:
        sub = [r for r in rows if group in ("all", r["dataset"], r["corruption"])]
        for method in METHODS:
            s = [r for r in sub if r["method"] == method]
            summary.append(dict(group=group, method=method, cases=len(s), scored_generations=sum(np.isfinite(r["generated_bf3"]) for r in s),
                                **{k: mean(r[k] for r in s) for k in METRICS}))
        for comp in ("raw", "published"):
            for k in METRICS:
                by_case = {(r["case_id"], r["method"]): r[k] for r in sub}
                diff = np.array([r[k] - by_case[r["case_id"], comp] for r in sub
                                 if r["method"] == "proposed"])
                diff = diff[np.isfinite(diff)]
                if not diff.size:
                    continue
                lo, hi = np.quantile(rng.choice(diff, (4000, len(diff))).mean(axis=1), [.025, .975])
                paired.append(dict(group=group, metric=k, comparison=f"proposed_minus_{comp}",
                                   cases=len(diff), mean_difference=diff.mean(), low95=lo, high95=hi))
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_differences.csv", paired)


def font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def gallery(pages, out):
    # Each PDF page contains all three arms for one prespecified case.
    width, tile = 1110, 344
    canvases = []
    for row, clean, conditions, renders in pages:
        canvas = Image.new("RGB", (width, 1000), "#f8f7f2")
        d = ImageDraw.Draw(canvas)
        d.text((24, 14), f"{row['dataset']}  /  {row['corruption']}  /  severity {row['severity']}",
               fill="#203b46", font=font(24))
        d.multiline_text((24, 54), textwrap.fill(row["prompt"], 78), fill="#15262d", font=font(22))
        for j, method in enumerate(METHODS):
            x = 24 + j * 360
            d.text((x, 125), LABELS[method], fill="#233940", font=font(22))
            for y, path in ((162, conditions[method]), (522, renders[method])):
                with Image.open(path) as im:
                    canvas.paste(im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (x,y))
        with Image.open(clean) as im:
            canvas.paste(im.convert("RGB").resize((100,100)), (24,885))
        d.text((138, 896), "Intact reference condition", fill="#203b46", font=font(18))
        d.text((138, 932), f"{row['case_id']}    |    diffusion seed {row['generation_seed']}", fill="#203b46", font=font(17))
        canvases.append(canvas)
    canvases[0].save(out / "visual_comparison.pdf", save_all=True, append_images=canvases[1:],
                     resolution=140, quality=90)
    for name in ("coco2017", "quickdraw"):
        index = next((i for i, r in enumerate(pages) if r[0]["dataset"] == name and r[0]["corruption"] == "mixed"), None)
        if index is not None:
            canvases[index].save(out / f"example_{name}.jpg", quality=92)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path("runs/cases.jsonl"))
    p.add_argument("--data", type=Path, default=Path("data/sketch_repair_v1"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("runs/comparison"))
    p.add_argument("--conditions-only", action="store_true")
    p.add_argument("--skip-gallery", action="store_true")
    p.add_argument("--generation", type=Path, help="Generation output directory for this seed run")
    p.add_argument("--clip-csv", type=Path, nargs="+", help="Score CSVs with case_id, arm (or method), clip_cosine")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    clip, aesthetics, flagged_cases = {}, {}, set()
    if args.clip_csv:
        for path in args.clip_csv:
            with path.open() as f:
                for r in csv.DictReader(f):
                    method = r.get("arm", r.get("method"))
                    key = (r["case_id"], method)
                    if int(r.get("safety_flag", 0)):
                        flagged_cases.add(r["case_id"])
                    clip[key] = float(r["clip_cosine"] or "nan")
                    aesthetics[key] = float(r["aesthetic_score"] or "nan")
    rows, pages = [], []
    for case in (json.loads(line) for line in args.cases.read_text().splitlines()):
        key = case["case_id"]
        clean = args.data / case["clean"]
        ref = load_gray(clean) >= 128
        raw = args.data / case["source"]
        old_ink = load_gray(raw) >= 128
        conditions = {"raw": raw, "proposed": args.runs / "repair/predictions" / f"{key}.png",
                      "published": args.runs / "published/predictions" / f"{key}.png"}
        renders = {m: (args.generation or args.runs / "generation") / m / f"{key}.png" for m in METHODS}
        if not args.conditions_only:
            settings = []
            for method, path in renders.items():
                meta = json.loads(path.with_suffix(".json").read_text())
                spec = meta["settings"]
                if spec["case_id"] != key or spec["arm"] != method or spec["prompt"] != case["prompt"]:
                    raise ValueError(f"Case or prompt mismatch: {path}")
                if spec["condition_sha256"] != hashlib.sha256(conditions[method].read_bytes()).hexdigest():
                    raise ValueError(f"Render used a different condition: {path}")
                if meta["png_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError(f"Render hash mismatch: {path}")
                settings.append({k: v for k, v in spec.items() if k not in {"arm", "condition_sha256"}})
                if meta["safety_flag"]:
                    flagged_cases.add(key)
            if not all(item == settings[0] for item in settings[1:]):
                raise ValueError(f"Unmatched diffusion settings: {key}")
            case["generation_seed"] = settings[0]["seed"]
        for method in METHODS:
            pred = load_gray(conditions[method]) >= 128
            if pred.shape != ref.shape:
                raise ValueError(f"Unexpected prediction size {conditions[method]}")
            bf2, _ = boundary(pred, ref, 2)
            exact, _ = boundary(pred, ref, 0)
            bf3, rec3 = np.nan, np.nan
            if not args.conditions_only and key not in flagged_cases:
                gray = load_gray(renders[method])
                edges = cv2.Canny(gray, 100, 200).astype(bool)
                if edges.shape != ref.shape:
                    raise ValueError("Render at condition resolution for edge comparison")
                bf3, rec3 = boundary(edges, ref, 3)
            rows.append(dict(case_id=key, dataset=case["dataset"], method=method,
                             corruption=case["corruption"], severity=case["severity"], repair_f1=exact,
                             repair_bf2=bf2, missing_recall=subset_recall(pred, ref & ~old_ink),
                             intact_recall=subset_recall(pred, ref & old_ink),
                             extra_removed=subset_recall(~pred, old_ink & ~ref), generated_bf3=bf3,
                             generated_ref_recall3=rec3,
                             clip_cosine=clip[key, method] if args.clip_csv and key not in flagged_cases else np.nan,
                             aesthetic_score=aesthetics[key, method] if args.clip_csv and key not in flagged_cases else np.nan))
        if key not in flagged_cases:
            pages.append((case, clean, conditions, renders))
    write_csv(args.out / "per_case.csv", rows)
    summarize(rows, args.out)
    if not args.conditions_only and not args.skip_gallery:
        gallery(pages, args.out)
    print(f"{len(rows)} case-method records written to {args.out}")


if __name__ == "__main__":
    main()
