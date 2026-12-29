# Train on 100,000 distinct hand drawings

The scaled cohort contains 100,000 QuickDraw training sources, 2,000 validation sources and 2,000 test sources across 20 categories. Each source stores the original vector strokes once. The loader rasterizes each drawing at 512 × 512 and corrupts it in memory. See the [cohort documentation](../data/quickdraw_100k/README.md) and the [source data](https://github.com/googlecreativelab/quickdraw-dataset).

**Completed here.** The SQLite database, epoch-aware loader and fixed 120-source evaluation panel are prepared. A two-epoch trainer integration smoke test used a 96-source fixture. Published pilot results apply to the earlier training cohorts. A full model fit on this 100,000-source cohort is a separate run.

## Use the 80/10/10 split for the term project

The second database allocates the same 104,000 drawings to **83,200 training, 10,400 validation and 10,400 test**. Counts are balanced across 20 categories. A drawing and every corruption derived from it belong to the same split. The builder preserves the original validation and test memberships, including the fixed 120-source test panel. The LLaVA sketch decoder used every training and validation source in this split. The earlier ViT pilot trained on 1,200 drawings and selected its checkpoint and threshold using 24 of its 120 validation drawings. [LLaVA run](LLAVA.md) · [Split details](../data/quickdraw_80_10_10/README.md)

These commands verify the 80/10/10 split and fit the earlier ViT repairer using all 10,400 validation sources for model selection. Its validation loader evaluates three fixed corruptions per source. Reserve the test split for evaluation after choosing the architecture, hyperparameters and threshold.

```bash
.venv-experiment/bin/python experiment/resplit_quickdraw.py
.venv-experiment/bin/python experiment/repair.py train \
  --compact-db data/quickdraw_80_10_10/sketches.sqlite3 --out runs/quickdraw_80_10_10/repair \
  --epochs 6 --batch 16 --crop 256 --workers 4 --val-images 10400
```

## Read and benchmark the data

Run from the project root. The experiment environment needs a CUDA-compatible PyTorch, the [experiment dependencies](requirements.txt) and [data preparation dependencies](../requirements-data.txt).

```bash
.venv-data/bin/python experiment/prepare_quickdraw_100k.py --verify-only
.venv-experiment/bin/python experiment/compact_dataset.py --workers 4 --batch 16 --crop 256 --batches 128
```

The local CPU loader read **2,048 shuffled training examples in 0.367 seconds** in one measured run with cached files and the settings above. Throughput depends on worker count and filesystem cache. This measurement covers data preparation and batching only.

```python
from experiment.compact_dataset import CompactSketchDataset

db = 'data/quickdraw_100k/sketches.sqlite3'
train = CompactSketchDataset(db, split='train', seed=342, crop=256)
train.set_epoch(0)
row = train[1]
# row['input'] = damaged sketch, row['target'] = intact sketch
# Both are uint8 tensors [1, 256, 256], white strokes = 255.
# row['changed_label'] = pixelwise supervision; model input is the damaged sketch and prompt.
# row['prompt'] is a category template such as "a photo of an airplane".
```

Each training epoch includes four examples per source (identity, erasure, added lines and mixed damage), giving 400,000 training examples. Calling `set_epoch` before iterating an epoch changes the damage and training crops reproducibly. Persistent DataLoader workers observe the same epoch. The default validation/test set exposes the intact drawing and 12 fixed damaged variants at full resolution, including held-out warp. The checkpoint-selection option `--val-images` uses three fixed seen-corruption variants per selected source.

## Train and predict

The commands below run the scaled experiment when training is desired. With batch size 16, one full 400,000-example epoch entails 25,000 optimizer updates. Use distinct output directories for independent runs.

```bash
.venv-experiment/bin/python experiment/repair.py train \
  --compact-db data/quickdraw_100k/sketches.sqlite3 --out runs/quickdraw_100k/repair \
  --epochs 6 --batch 16 --crop 256 --workers 4 --val-images 120

.venv-experiment/bin/python experiment/export_compact_cases.py --count 120
.venv-experiment/bin/python experiment/repair.py predict \
  --cases runs/quickdraw_100k/cases.jsonl --data data/quickdraw_100k/evaluation \
  --out runs/quickdraw_100k/repair
```

For a text ablation, repeat training with the same seed and settings, adding `--without-text` and selecting a separate output directory. The matched correct/empty/mismatched prompt predictions also come from the regular predictor.

## Compare three generation methods

The exported panel is in [cases.jsonl](../runs/quickdraw_100k/cases.jsonl). It contains **one damaged condition per independent test drawing**, with 6 sources per category and 10 per corruption/severity combination at the default count of 120. Source selection and damage are fixed before training. Any count between 1 and 2,000 is supported. Counts above 19 cover all 20 categories. Smaller counts draw a seeded subset. Use a new `--data` and `--runs-root` for a different panel. One useful smaller setting is `--count 60`, which includes 3 drawings per category and 5 per damage/severity combination.

After fitting the scaled model and predicting its conditions, the following commands use the original public cleanup weights for the published method and the same frozen Scribble ControlNet for all three arms.

```bash
PYTHONPATH=runs/published/pydeps .venv-experiment/bin/python experiment/published.py \
  --cases runs/quickdraw_100k/cases.jsonl --dataset data/quickdraw_100k/evaluation \
  --output runs/quickdraw_100k/published --device cuda
.venv-experiment/bin/python experiment/generate.py \
  --data data/quickdraw_100k/evaluation --runs-root runs/quickdraw_100k
.venv-data/bin/python experiment/evaluate.py \
  --cases runs/quickdraw_100k/cases.jsonl --data data/quickdraw_100k/evaluation \
  --runs runs/quickdraw_100k --out runs/quickdraw_100k/comparison --skip-gallery \
  --clip-csv runs/quickdraw_100k/generation/scores_*.csv
```

The PNG exporter writes only selected conditions, their clean references and change labels. The 100,000 training drawings remain in the indexed vector database. Every generated case records its source ID and generation seed. All three arms use that same prompt and seed.
