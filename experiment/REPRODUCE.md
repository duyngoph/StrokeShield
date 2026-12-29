# Reproduce StrokeShield

Run these commands from the repository root on Linux. To browse the archived results, start with the [matched report](../runs/vit_matched_test/REPORT.md).

## Set up the environments

The experiment was run on an NVIDIA DGX Spark. Use Python 3.11 and a PyTorch and torchvision build compatible with your CUDA hardware. The setup below assumes those packages are already installed in the Python environment used to create `.venv-experiment`.

```bash
python3 -m venv .venv-data
.venv-data/bin/python -m pip install -r requirements-data.txt

python -m venv --system-site-packages .venv-experiment
.venv-experiment/bin/python -m pip install -r requirements-data.txt -r experiment/requirements.txt matplotlib
```

## Prepare the data and pretrained weights

The compact QuickDraw builder excludes source drawings from the two pilot datasets. Prepare the pilots' sketch portions first. Building the larger cohort streams the upstream QuickDraw files across 20 categories and stores the selected vector drawings in SQLite. The [COCO pilot instructions](../DATASET.md#prepare-or-expand) cover the separate photo experiment.

```bash
.venv-data/bin/python scripts/prepare_sketch_data.py --skip-coco
.venv-data/bin/python experiment/prepare_sketch_followup.py
.venv-data/bin/python experiment/prepare_quickdraw_100k.py
.venv-experiment/bin/python experiment/resplit_quickdraw.py

.venv-experiment/bin/python experiment/download_generation.py
.venv-experiment/bin/hf download llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
  model.safetensors config.json tokenizer.json tokenizer_config.json added_tokens.json \
  chat_template.json preprocessor_config.json processor_config.json special_tokens_map.json merges.txt vocab.json \
  --revision 74dd0bf867a4cda7950c17663794267c60cf4b40 \
  --local-dir runs/weights/llava_onevision_0_5b
```

The download scripts populate local directories. The separate upstream `ControlNet/` checkout is optional. StrokeShield loads ControlNet through Diffusers. [Pretrained sources](download_generation.py) · [Dataset split](../data/quickdraw_80_10_10/README.md)

## Train the repairers

Train LLaVA first so that the ViT trainer can read its data recipe and validation logs. For the seven-condition baseline comparison, train the older QuickDraw pilot ViT as well.

```bash
.venv-experiment/bin/python -u experiment/train_llava_repair.py \
  --batch-size 32 --workers 4 --vision-size 112 --device cuda --epochs 3
.venv-experiment/bin/python -u experiment/train_vit_matched.py --device cuda
.venv-experiment/bin/python -u experiment/repair.py train \
  --data data/quickdraw_followup --out runs/sketch_followup/repair
```

The selected full-cohort weights are written to `runs/llava_repair_80_10_10/best.pt` and `runs/vit_repair_80_10_10/best.pt`. Use either with the [single-sketch CLI](../README.md#run-on-your-own-sketch). The baseline comparison also uses the two published Simo-Serra cleanup checkpoints and evaluation backbones described below.

## Evaluate the held-out set

The commands below save a fresh benchmark under `runs/reproduction/`. The full baseline stage renders 72,800 images and can resume from verified outputs. The matched stage adds the full-cohort ViT arm and scores the joint set. [Evaluation protocol](TEST_COMPARISON.md)

```bash
mkdir -p runs/published/weights runs/weights/clean_fid \
  runs/photo_metrics/lpips_cache/hub/checkpoints
curl -fL https://esslab.jp/~ess/data/sketch_mse.t7 -o runs/published/weights/sketch_mse.t7
curl -fL https://esslab.jp/~ess/data/sketch_gan.t7 -o runs/published/weights/sketch_gan.t7
curl -fL https://download.pytorch.org/models/alexnet-owt-7be5be79.pth \
  -o runs/photo_metrics/lpips_cache/hub/checkpoints/alexnet-owt-7be5be79.pth
curl -fL https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt \
  -o runs/weights/clean_fid/inception-2015-12-05.pt

baseline_run=runs/reproduction/baseline
matched_run=runs/reproduction/matched
.venv-experiment/bin/python experiment/prepare_llava_test.py --out "$baseline_run"
.venv-experiment/bin/python experiment/test_sketch_repairs.py panel --out "$baseline_run"
.venv-experiment/bin/python experiment/test_sketch_repairs.py remainder --out "$baseline_run"
.venv-experiment/bin/python experiment/test_sketch_repairs.py summarize --out "$baseline_run"
.venv-experiment/bin/python -u experiment/run_full_test.py --run "$baseline_run"
.venv-experiment/bin/python experiment/evaluate_matched_vit.py transfer \
  --baseline "$baseline_run" --out "$matched_run"
.venv-experiment/bin/python -u experiment/evaluate_matched_vit.py all \
  --baseline "$baseline_run" --out "$matched_run"
```

The matched run verifies that the current generator reproduces three archived reference renders pixel for pixel. If using a different GPU or software stack, generate the baseline and matched arm on the same stack. For the earlier pilot experiments, see the [pilot runbook](README.md).
