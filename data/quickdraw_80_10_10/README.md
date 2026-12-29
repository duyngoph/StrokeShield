# QuickDraw 80/10/10 split

This is an alternative allocation of the same 104,000 human drawings as the [original cohort](../quickdraw_100k/README.md). Counts refer to distinct source drawings. All damage variants of a drawing stay in its assigned split. All 20 categories occur in each split.

| Split | Drawings per category | Total drawings | Use |
|---|---:|---:|---|
| Train | 4,160 | 83,200 | Fit repair weights |
| Validation | 520 | 10,400 | Select hyperparameters, checkpoint and repair threshold |
| Test | 520 | 10,400 | Evaluate the selected system |

Within each category, the builder ranks the original training IDs by SHA-256 of `342/{category}/{key_id}`. It transfers the first 420 to validation and the next 420 to testing. The original 2,000 validation and 2,000 test drawings keep their roles and indices, including all 120 drawings in the previously exported test panel. The original data preparation removed exact ID and raster matches to the preceding pilots. The [archived verification summary](reference_summary.json) records file digests, counts and the checks comparing each drawing with its original strokes and raster digest. Each new build writes its own `summary.json`.

From the project root, this command builds the new database or verifies an existing build.

```bash
.venv-experiment/bin/python experiment/resplit_quickdraw.py
```

The compact loader emits four repair pairs per training drawing each epoch (332,800 pairs). To use all 10,400 validation drawings for checkpoint selection, pass both `--compact-db data/quickdraw_80_10_10/sketches.sqlite3` and `--val-images 10400` to `experiment/repair.py train`. The trainer selects three fixed variants per validation drawing (31,200 pairs). Use a fresh training output directory for this cohort. For a new generation panel, set `--db` to this database and use separate `--data` and `--runs-root` directories when invoking `experiment/export_compact_cases.py`. The recorded export includes the database digest and the number of selected test cases.

Ground truth here is the original sketch. Prompts are derived from category names. QuickDraw supplies no paired photographs. Drawings were contributed by Quick, Draw! players and distributed by Google under CC BY 4.0. [Source dataset](https://github.com/googlecreativelab/quickdraw-dataset) · [License](https://creativecommons.org/licenses/by/4.0/)
