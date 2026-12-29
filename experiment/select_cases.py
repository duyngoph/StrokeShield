"""Select source-disjoint, paired cases before comparing methods."""
import argparse
import json
import random
from pathlib import Path

KINDS = ("erase", "extra", "mixed", "warp")
CATEGORIES = ("airplane", "bicycle", "cat", "chair", "dog", "house")


def select(root, seed):
    rng = random.Random(seed)
    cases = []
    for split in ("test", "external_test"):
        rows = [json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines()]
        used = set()
        for k, kind in enumerate(KINDS):
            for i, level in enumerate((1, 2, 3)):
                category = CATEGORIES[(3 * k + i) % len(CATEGORIES)]
                candidates = [r for r in rows if r["corruption"] == kind and r["severity"] == level
                              and r["id"] not in used and (split == "test" or r["category"] == category)]
                r = rng.choice(sorted(candidates, key=lambda r: r["id"]))
                used.add(r["id"])
                cases.append(dict(r, case_id=f"{r['id']}_{kind}_{level}", generation_seed=rng.randrange(2**31)))
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/sketch_repair_v1"))
    p.add_argument("--out", type=Path, default=Path("runs/cases.jsonl"))
    p.add_argument("--seed", type=int, default=342)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in select(args.root, args.seed)))
