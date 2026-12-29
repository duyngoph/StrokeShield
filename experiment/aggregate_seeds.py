"""Average the paired seed repeats within each source before estimating uncertainty."""
import argparse
import csv
from pathlib import Path

from evaluate import METRICS, mean, summarize, write_csv


def read_run(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    keyed = {(r["case_id"], r["method"]): r for r in rows}
    if len(rows) != len(keyed):
        raise ValueError(f"Duplicate case-method results in {path}")
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs/comparison"))
    args = parser.parse_args()
    runs = [read_run(f) for f in args.inputs]
    if not all(x.keys() == runs[0].keys() for x in runs):
        raise ValueError("Different case-method pairs across seeds")
    rows = []
    for key, first in runs[0].items():
        row = first.copy()
        for metric in METRICS:
            row[metric] = mean(float(run[key][metric]) for run in runs)
        rows.append(row)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_source.csv", rows)
    summarize(rows, args.out)


if __name__ == "__main__":
    main()
