# Pilot sketch-repair experiments

The [LLaVA sketch decoder experiment](LLAVA.md) uses a pretrained vision-language model and the category-balanced 80/10/10 split of the 104,000-source QuickDraw cohort.

The [test-set comparison](TEST_COMPARISON.md) evaluates sketch recovery against the intact drawing and compares frozen ControlNet generations across repair methods. Use the [reproduction guide](REPRODUCE.md) to run the full-cohort LLaVA and matched ViT experiments.

The three generation arms use a corrupted sketch directly, a repaired sketch predicted by the proposed model, or the output of Simo-Serra et al.'s published sketch cleanup network. Each feeds a frozen Stable Diffusion 1.5 pipeline. COCO cases use the Canny ControlNet v1.1 checkpoint and QuickDraw cases use the Scribble v1.1 checkpoint.

## Inputs and controls

The fixed cases in `runs/cases.jsonl` comprise 12 held-out COCO photos and 12 external QuickDraw drawings. Each domain includes one independent source for every combination of four corruption types and three severity levels. The human drawings span six categories. Comparisons are paired by source, damage, generation prompt and diffusion seed. The second run adds 1000003 to each case seed. Both use 512 × 512 output, 15 UniPC denoising steps, guidance scale 7.5 and control strength 1.0.

The repair network extracts convolutional features, divides the low-resolution representation into patch tokens, adds 2D positions, and applies self-attention followed by cross-attention to frozen SD 1.5 CLIP text tokens. A convolutional decoder uses skip connections to preserve high-resolution features and predicts a correction to the input logits. Its loss combines weighted binary cross-entropy and soft Dice. Training uses only COCO training pairs. Six passes over 8,000 pairs from 2,000 photos give 3,000 updates of batch size 16. At inference the repair network sees the damaged map and prompt. The original image, clean edges and synthetic change mask are training/evaluation labels. A validation set of 72 variants from 24 different COCO images selects the checkpoint and binary threshold. Model settings and validation history are recorded in `runs/repair/training.json`.

The published model uses the [authors’ SIGGRAPH 2016 weights](https://esslab.jp/~ess/en/research/sketch/) without task-specific fine-tuning. It predicts grayscale linework, which is inverted back to white ink and passed directly to ControlNet. It was developed for rough sketch simplification. Comparing it to a model trained on our synthetic damage measures transfer as well as architectural differences. Checkpoint details are recorded in `runs/published/provenance.json`.

## Reproduce the comparison

Work from the project root. Set up the data and experiment environments and prepare the full pilot dataset with COCO and QuickDraw. The recorded runtime used Python 3.11, PyTorch 2.14 with CUDA 13.0, Diffusers 0.35.2, Transformers 4.56.2, Accelerate 1.16.0 and Pillow 12.3.0. The published model uses torchfile 0.1.0. [Environment setup](REPRODUCE.md#set-up-the-environments) · [Pilot dataset preparation](../DATASET.md#prepare-or-expand)

```bash
python3 experiment/select_cases.py
.venv-experiment/bin/python experiment/download_generation.py
mkdir -p runs/published/weights
curl -fL https://esslab.jp/~ess/data/sketch_mse.t7 -o runs/published/weights/sketch_mse.t7

.venv-experiment/bin/python experiment/repair.py train
.venv-experiment/bin/python experiment/repair.py predict
.venv-experiment/bin/python experiment/repair.py train --without-text --out runs/image_only
.venv-experiment/bin/python experiment/repair.py predict --without-text --out runs/image_only
PYTHONPATH=runs/published/pydeps .venv-experiment/bin/python experiment/published.py --device cuda
.venv-experiment/bin/python experiment/generate.py
.venv-experiment/bin/python experiment/generate.py --seed-offset 1000003 --output runs/generation_repeat

.venv-data/bin/python experiment/evaluate.py --out runs/comparison/seed1 --clip-csv runs/generation/scores_*.csv
.venv-data/bin/python experiment/evaluate.py --out runs/comparison/seed2 --generation runs/generation_repeat --skip-gallery --clip-csv runs/generation_repeat/scores_*.csv
.venv-data/bin/python experiment/aggregate_seeds.py runs/comparison/seed1/per_case.csv runs/comparison/seed2/per_case.csv
.venv-data/bin/python experiment/prompt_ablation.py
.venv-data/bin/python experiment/blind_review.py
```

## How to interpret the outputs

- **Sketch recovery.** Exact foreground F1 balances precision and recall of clean ink after thresholding the condition at 128/255. The CSV also records a two-pixel-tolerant F1, recall on erased strokes, recall on surviving strokes, and removal of added ink. Subset recall is undefined when a corruption has no relevant pixels.
- **Generated structure.** Apply Canny thresholds 100/200 to the generated image. Compute the harmonic mean of precision and recall relative to the intact condition, allowing matches within three pixels in either direction. This proximity score allows many-to-one matches and penalizes plausible photo texture that is absent in a sparse sketch. The accompanying contour recall counts the fraction of reference ink close to a generated edge.
- **Text alignment.** CLIP ViT-B/32 cosine similarity compares the generated image and case prompt. Captions contain varying amounts of shape information. QuickDraw uses a category template.
- **Aesthetic quality.** The [LAION V1 linear predictor](https://github.com/LAION-AI/aesthetic-predictor) scores the normalized CLIP ViT-B/32 image embedding. Treat it as a model prediction of aesthetic preference. The unfilled blinded review ballot supports independent human judgments.
- **Uncertainty.** Average the two seeds within each case. Bootstrap paired source-level differences over the 24 distinct test sources with 4,000 resamples. The exploratory per-domain and per-corruption breakdowns contain fewer cases. For any filtered render, omit its matched case across arms for that seed's generation metrics. Sketch metrics still use the source condition.
- **Prompt ablation.** Hold the damaged input and trained weights fixed and use correct, empty, and mismatched prompts to test sensitivity to language. The separately trained image-only variant also tests whether access to text during training improves recovery. These diagnostics concern the intermediate condition.

## Follow-up on human sketches

The initial COCO-trained model lost most of the ink in the QuickDraw transfer test. The follow-up fits the same model and loss on a fresh set of human drawings, with no reuse of any of the 600 original QuickDraw sources. Drawing IDs and intact raster hashes are disjoint across the new partitions and the earlier sketch benchmark. The preparation script takes a bounded pool of recognized drawings with multiple strokes per category and selects 200 training, 20 validation and 12 testing drawings for each of the six categories. It produces 4,800 training pairs from 1,200 sources. Both model variants use six passes, 1,800 optimizer updates, and the same validation selection rule as the original run. For generation, a fixed 24-case subset samples two sources for each corruption/severity combination. This follow-up uses one shared generation seed per source. Its prompts are category templates, so language sensitivity is limited to object identity.

```bash
.venv-data/bin/python experiment/prepare_sketch_followup.py
study=runs/sketch_followup
sketch_data=data/quickdraw_followup
.venv-experiment/bin/python experiment/repair.py train --data "$sketch_data" --out "$study/repair"
.venv-experiment/bin/python experiment/repair.py predict --data "$sketch_data" --out "$study/repair" --cases "$study/cases.jsonl"
.venv-experiment/bin/python experiment/repair.py train --without-text --data "$sketch_data" --out "$study/image_only"
.venv-experiment/bin/python experiment/repair.py predict --without-text --data "$sketch_data" --out "$study/image_only" --cases "$study/cases.jsonl"
PYTHONPATH=runs/published/pydeps .venv-experiment/bin/python experiment/published.py --dataset "$sketch_data" --output "$study/published" --cases "$study/cases.jsonl" --device cuda
.venv-experiment/bin/python experiment/generate.py --data "$sketch_data" --runs-root "$study"
.venv-data/bin/python experiment/evaluate.py --data "$sketch_data" --runs "$study" --cases "$study/cases.jsonl" --out "$study/comparison" --clip-csv "$study"/generation/scores_*.csv
.venv-data/bin/python experiment/prompt_ablation.py --data "$sketch_data" --runs "$study"
```

## Run a new sketch and prompt

For a PNG drawing with dark ink on white paper, use the trained human-sketch model. The CLI saves the repaired white-on-black condition and the generated RGB image. Use `--ink light` for a condition image from this dataset and `--domain canny` for photo-derived edges.

```bash
.venv-experiment/bin/python experiment/repair_sketch.py my_sketch.png "a photo of a bicycle" --generate --output runs/my_bicycle
```

To reproduce the broader repair-only ablation and visual artifacts for the follow-up, run the commands below from the same working directory after generation. The blinded PDF and empty ballot can be distributed to reviewers. Keep the answer key with the study coordinator.

```bash
.venv-experiment/bin/python experiment/full_repair_eval.py
.venv-data/bin/python experiment/blind_review.py --cases runs/sketch_followup/cases.jsonl --dataset data/quickdraw_followup --images runs/sketch_followup/generation --out runs/sketch_followup/comparison/review
.venv-experiment/bin/python experiment/plot_results.py runs/sketch_followup/comparison/per_case.csv runs/sketch_followup/comparison/quality.png
```

The [measured results](RESULTS.md) include the three-way generation comparison and the 936-variant prompt ablation. The [large-dataset guide](SCALE.md) covers the separate cohort of 100,000 unique training sketches.
