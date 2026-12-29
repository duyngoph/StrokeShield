# Data for repairing corrupted ControlNet conditions

The [100,000-drawing training set](data/quickdraw_100k/README.md) contains 20 human-drawn categories with 2,000 additional validation and 2,000 additional test drawings. It stores vector strokes and constructs training pairs during loading. The pilot datasets described below underlie the [completed comparison](experiment/RESULTS.md). See the [large-dataset training guide](experiment/SCALE.md) for the expanded experiment.

The full-cohort LLaVA and ViT repairers use the same 104,000 source drawings in an exact 80/10/10 partition with 83,200 training, 10,400 validation and 10,400 test drawings. This allocation is category-balanced and keeps all variants of each drawing together. [Matched training and evaluation](experiment/REPRODUCE.md) · [Split and verification](data/quickdraw_80_10_10/README.md)

The pilot dataset contains **2,500 COCO photos with captions** and **600 human
QuickDraw sketches**. All processed conditions are 512×512, white strokes on a
black background. Run the preparation command below if the data is not present.
`data/sketch_repair_v1/summary.json` records a completed preparation run, and
`validation.json` records integrity checks.

## Sources and intended use

| Source | What we use | Purpose |
|---|---|---|
| [COCO 2017](https://cocodataset.org/#download) | Photos, original captions, per-image license metadata | Paired synthetic Canny-condition repair and downstream image generation |
| [QuickDraw](https://github.com/googlecreativelab/quickdraw-dataset) | Simplified vector strokes from cat, dog, bicycle, airplane, chair, house | External human-sketch evaluation, with and without added synthetic corruption |

COCO's [official download listing](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm)
provides the archive and image locations. The script downloads the 241 MB
annotations archive and selected individual photos, not the full image archives.
It keeps all original captions and selects the lowest annotation-ID caption as
the default prompt. Original source URLs and image license IDs are preserved;
the license mapping is in `data/raw/coco/licenses.json`. COCO annotations are
CC BY 4.0; image licenses vary. See [COCO terms](https://cocodataset.org/#termsofuse).

QuickDraw is CC BY 4.0. We stream the first 100 recognized, multi-stroke drawings
per category: this is a convenience subset, **not a representative random sample**.
Only drawing IDs, category names, and strokes are retained from the records.
The 256-coordinate vectors are rasterized at 512 pixels; this adds no new detail.
QuickDraw prompts are explicitly marked category templates, not image captions.

**An intact QuickDraw drawing is not a professionally corrected sketch.** It is
the reference only for recovering synthetic damage we add to that drawing.
QuickDraw has no paired photo here: do not use it for photo reconstruction loss
or claim pixel-aligned sketch-to-photo supervision. Evaluate naturally rough
drawings qualitatively, and compare Canny-to-sketch transfer separately.
Use a scribble-compatible ControlNet for real sketches; a Canny model can be
tested for domain transfer, but the condition distributions differ.

## Fixed splits

| Manifest | Distinct sources | Repair examples | Source partition |
|---|---:|---:|---|
| `train.jsonl` | 2,000 | 8,000 | COCO train2017 |
| `val.jsonl` | 250 | 3,250 | Separate COCO train2017 images |
| `test.jsonl` | 250 | 3,250 | COCO val2017 |
| `external_test.jsonl` | 600 | 7,800 | QuickDraw; never used to train or tune |

Selection uses seed 342 and splits source IDs **before** generating corruption.
Training has one intact example and one each of erasure, added strokes, and
mixed corruption per image, with deterministic severities 1–3. Evaluation has
the intact example plus all four corruption types at each of three severities.
Smooth spatial warping is held out from training. Do not tune warp-specific
settings on validation if reporting warp as an unseen-corruption result.

These are synthetic circular erasures and random polylines, not a full model of
human drawing errors. Canny maps (thresholds 100, 200) are pseudo-targets, not
human ground-truth contours. Photos are aspect-preserving letterboxed; padding
seams are suppressed in the edges. This choice preserves the captioned scene
but introduces padding into downstream photo targets.

## Prepare or expand

From the project root:

```bash
python3 -m venv .venv-data
.venv-data/bin/pip install -r requirements-data.txt
.venv-data/bin/python scripts/prepare_sketch_data.py
.venv-data/bin/python scripts/validate_sketch_data.py data/sketch_repair_v1
```

The downloader uses the official HTTP COCO endpoint (its custom hostname does
not serve a matching HTTPS certificate). QuickDraw uses HTTPS. It does not
disable TLS verification. Downloads use temporary files and retries. A repeated
run reuses completed downloads and regenerates deterministic derived files.
Never run two preparation processes against the same output directory.

For a larger experiment, use a new output directory:

```bash
.venv-data/bin/python scripts/prepare_sketch_data.py \
  --train 10000 --val 1000 --test 1000 \
  --output data/sketch_repair_10k
```

This shares the raw download cache. Do not pool different dataset versions:
changing split sizes can change membership. Fixed corruption variants are a
starter; for longer training, generate new corruptions on the fly while keeping
the source split fixed. Keep validation/test corruption seeds frozen.

## Files and loading

Each JSONL row provides `source` (corrupted condition), `clean` (repair target),
`target` (photo or null), `prompt`, source ID, split, corruption, severity, seed,
and provenance. All paths are relative to the processed dataset root.

`changed_mask` is the exact pixel difference between clean and corrupted maps.
It is an **oracle supervision label**, not an inference-time model input.
`hole_mask` is supplied only for erasure-only rows; white means a deliberately
erased region. Partial-convolution experiments may use its inverse as a validity
mask, but must be reported separately as **known-mask** experiments. Giving
oracle masks to one method and withholding them from another is not a fair
blind-repair comparison.

```python
from sketch_dataset import RepairDataset, ControlNetDataset

root = 'data/sketch_repair_v1'
repair = RepairDataset(root, 'train', include_auxiliary_labels=True)
sample = repair[0]
# sample['input'], sample['target']: float32 [1, 512, 512], values in [0, 1]
# sample['changed_label']: auxiliary training label, never concatenate to input

control = ControlNetDataset(root, 'train', condition='source')
# Original ControlNet format: hint = HWC RGB [0,1], jpg = HWC RGB [-1,1], txt.
# condition='clean' produces the clean-condition baseline.
```

Both classes implement the dataset interface accepted by PyTorch DataLoader.
Use the preparation environment to build the data and the CUDA-compatible
experiment environment to train. [Environment setup](experiment/REPRODUCE.md#set-up-the-environments)

Preview images: `preview_coco.png` and `preview_sketches.png` in the output folder.
For evaluation, report results per corruption and severity, include preservation
on intact input, and aggregate uncertainty over **source images**, not variants.
Measure both condition restoration and downstream generation. Do not interpret
all 22,300 variants as independent source images.

## Related datasets for later

[Sketchy](https://faculty.cc.gatech.edu/~hays/tmp/sketchy-database.pdf) has human
sketch/photo associations and is worth adding for broader external evaluation.
It has **not** been downloaded by this pipeline. Photo association does not
guarantee pixel alignment with a sketch, so it is not automatically a clean
edge-repair target.
