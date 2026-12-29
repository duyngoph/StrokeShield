"""Build fresh QuickDraw train, validation and test splits after measuring Canny-to-sketch transfer."""
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_sketch_data import QUICKDRAW, examples, write_jsonl

CATEGORIES = ("airplane", "bicycle", "cat", "chair", "dog", "house")
SPLITS = {"train": 200, "val": 20, "test": 12}
SEED = 98342


def raster(strokes):
    image = np.zeros((512, 512), dtype="uint8")
    for stroke in strokes:
        xy = np.array(list(zip(*stroke[:2])), dtype="float32")
        pts = np.rint(xy / 255 * 480 + 16).astype("int32")
        if len(pts) == 1:
            cv2.circle(image, tuple(pts[0]), 1, 255, -1)
        else:
            cv2.polylines(image, [pts], False, 255, 2)
    return image


def fetch(category, forbidden, raw):
    path = raw / f"{category}.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines()]
    for attempt in range(3):
        try:
            selected = []
            with urllib.request.urlopen(QUICKDRAW + category + ".ndjson", timeout=60) as response:
                for line in response:
                    d = json.loads(line)
                    if "quickdraw_" + str(d["key_id"]) not in forbidden and d["recognized"] and len(d["drawing"]) >= 2:
                        selected.append({k: d[k] for k in ("drawing", "key_id", "word")})
                    if len(selected) == 400:
                        break
            if len(selected) != 400:
                raise ValueError(f"Insufficient sketches in {category}")
            write_jsonl(path, selected)
            return selected
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def main():
    old_root = ROOT / "data/sketch_repair_v1"
    out = ROOT / "data/quickdraw_followup"
    raw = ROOT / "data/raw/quickdraw_followup"
    run = ROOT / "runs/sketch_followup"
    out.mkdir(parents=True, exist_ok=True)
    old = {r["id"]:r for r in map(json.loads,(old_root/"external_test.jsonl").read_text().splitlines())}
    ids = set(old)
    hashes = set()
    for r in old.values():
        with Image.open(old_root / r["clean"]) as im:
            hashes.add(hashlib.sha256(im.tobytes()).digest())
    manifests = {split:[] for split in SPLITS}
    cv2.setNumThreads(1)
    for j, category in enumerate(CATEGORIES):
        candidates = fetch(category, ids, raw)
        random.Random(SEED+j).shuffle(candidates)
        pool = iter(candidates)
        for split, size in SPLITS.items():
            for _ in range(size):
                for d in pool:
                    ident = "quickdraw_" + str(d["key_id"])
                    clean = raster(d["drawing"])
                    digest = hashlib.sha256(clean.tobytes()).digest()
                    if ident not in ids and digest not in hashes:
                        break
                else:
                    raise ValueError("Source pool exhausted")
                ids.add(ident)
                hashes.add(digest)
                rec = dict(id=ident, split=split, dataset="quickdraw", condition_type="human_sketch",
                           category=category, target=None, prompt=f"a photo of a {category}",
                           prompt_source="category_template", download_url=QUICKDRAW+category+".ndjson",
                           license="CC BY 4.0")
                manifests[split].extend(examples(out,rec,clean,SEED,evaluation=split != "train"))
        print(f"Prepared {category}", flush=True)
    for split, rows in manifests.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    used = set()
    cases = []
    rng = random.Random(SEED)
    for rep in range(2):
        for k, kind in enumerate(("erase","extra","mixed","warp")):
            for i in range(3):
                cat = CATEGORIES[(3*k+i+2*rep) % len(CATEGORIES)]
                candidates = [r for r in manifests["test"] if r["id"] not in used and r["corruption"] == kind
                              and r["category"] == cat and r["severity"] == i+1]
                r = rng.choice(candidates)
                used.add(r["id"])
                cases.append(dict(r,case_id=f"{r['id']}_{kind}_{i+1}",generation_seed=rng.randrange(2**31)))
    write_jsonl(run / "cases.jsonl",cases)
    summary = {split: {"sources": len({r["id"] for r in rows}), "variants": len(rows)}
               for split, rows in manifests.items()}
    (out/"summary.json").write_text(json.dumps(dict(splits=summary, previous_sources_excluded=len(old),
        no_duplicate_clean_rasters=True, seed=SEED, test_render_sources=len(cases)),indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
