"""Does changing only the repair prompt affect recovery on the matched cases?"""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import boundary, load_gray, subset_recall, write_csv, mean


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--data", type=Path, default=Path("data/sketch_repair_v1"))
    args = p.parse_args()
    out = args.runs / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    modes = {"correct": "predictions", "empty": "blank", "mismatched": "mismatched"}
    if (args.runs / "image_only/predictions").exists():
        modes["trained_image_only"] = None
    for line in (args.runs / "cases.jsonl").read_text().splitlines():
        r = json.loads(line)
        ref = load_gray(args.data / r["clean"]) >= 128
        raw = load_gray(args.data / r["source"]) >= 128
        predictions = {label: load_gray((args.runs / "repair" / folder if folder else args.runs / "image_only/predictions") / (r["case_id"]+".png")) >= 128
                       for label, folder in modes.items()}
        for name, pred in predictions.items():
            score, _ = boundary(pred, ref, 0)
            rows.append(dict(case_id=r["case_id"], dataset=r["dataset"], mode=name, repair_f1=score,
                             missing_recall=subset_recall(pred, ref & ~raw),
                             pixels_different_from_correct=int(np.count_nonzero(pred != predictions["correct"]))))
    write_csv(out / "prompt_ablation.csv", rows)
    summaries = []
    for domain in ["all", *sorted({row["dataset"] for row in rows})]:
        for name in modes:
            ss = [r for r in rows if r["mode"] == name and domain in (r["dataset"], "all")]
            summaries.append(dict(group=domain, mode=name, cases=len(ss), repair_f1=mean(r["repair_f1"] for r in ss),
                                  missing_recall=mean(r["missing_recall"] for r in ss),
                                  mean_changed_pixels=mean(r["pixels_different_from_correct"] for r in ss)))
    write_csv(out / "prompt_summary.csv", summaries)


if __name__ == "__main__":
    main()
