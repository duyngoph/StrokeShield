# QuickDraw training and evaluation cohort

This SQLite database holds **100,000 independent human sketches for training**, 2,000 for validation, and 2,000 for testing. Each of 20 categories contributes 5,000, 100, and 100 drawings respectively. All three splits have the same categories. Evaluation measures generalization to other drawings within these categories. The prompts identify the category and carry limited information about fine details.

The original six pilot categories (airplane, bicycle, cat, chair, dog, house) are included alongside apple, backpack, bird, bus, butterfly, camera, car, fish, flower, guitar, sailboat, shoe, tree, and umbrella. Selection is uniform within each category among recognized drawings with at least two strokes, before exclusion of duplicates and sketches already used in the pilot or follow-up.

## Contents

* `sketches.sqlite3` stores the indexed split records. Query table `sketches` by `(split, idx)`. Split indices start at zero and interleave categories to support efficiently sampled subsets.
* `key_id` is the original QuickDraw string identifier. `category` is the original word. `drawing` is JSON containing each stroke's x and y coordinate sequences on the simplified 256-coordinate grid.
* `raster_sha256` is the digest of the uint8 white-on-black 512×512 raster returned by `experiment/quickdraw_raster.py`. The original drawing remains the reconstruction target. Changed-pixel labels come from comparing a corrupted raster with the target.
* `summary.json` records completed counts, exclusion counts, upstream object generations, digests, database size, and checks run.
* `source_reservoirs/` holds compressed intermediate stroke samples, per-category source hashes, and metadata. It supports offline rebuilding after the first download.

## Preparation and verification

From the project root with dependencies from `requirements-data.txt` installed:

```bash
.venv-data/bin/python experiment/prepare_quickdraw_100k.py
.venv-data/bin/python experiment/prepare_quickdraw_100k.py --verify-only
```

The builder reads every source record in each official category file. It verifies each full Google Cloud object against its advertised MD5 digest, computes its SHA-256 digest, and uses seeded reservoir sampling to retain 5,800 eligible candidates per category. Seeded shuffling assigns drawings to splits after prior-use and duplicate exclusion. The SQLite build is atomic and the independent verification re-renders every stored sketch and checks its hash. Exact-ID and exact-raster checks include all 600 pilot sketches, every prior follow-up split, and the raw candidates collected for that follow-up.

Only stroke vectors are persisted for training. Read a drawing by index, render it on demand, and corrupt it with the experiment's deterministic data pipeline. Use a fixed evaluation seed. Multiple damage variants of the same drawing belong to one source split.

## Attribution and use

Drawings contributed by players of Google's Quick, Draw! game, distributed by Google, Inc. under Creative Commons Attribution 4.0 International. This project selected a subset of the simplified vectors, indexed them, rasterized them, and introduced synthetic damage for evaluation. [Official dataset](https://github.com/googlecreativelab/quickdraw-dataset) · [License](https://creativecommons.org/licenses/by/4.0/)

The cohort has no paired photographs. A clean target represents the intact original drawing, including the artist's choices. The checksum checks detect exact duplicates; independent drawings can still depict similar shapes.
