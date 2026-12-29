# StrokeShield

**Sketch repair for ControlNet.** StrokeShield learns to clean corrupted drawings before they guide a frozen Stable Diffusion 1.5 and Scribble ControlNet pipeline. It takes a damaged sketch and a text prompt and produces a repaired conditioning image.

![A damaged apple sketch and the same-seed ControlNet renders produced by six methods and the intact sketch](runs/llava_test_comparison/generation_metrics_panel/example_mixed.jpg)

In this example from the original test panel, stray lines in the sketch become marks across the apple. The LLaVA decoder removes those lines before rendering. [Original panel and test design](experiment/TEST_COMPARISON.md)

## Results

The main experiment uses 104,000 QuickDraw drawings across 20 categories. Both full-cohort models trained on the same 83,200 drawings for 7,800 updates and selected their checkpoint and stroke threshold on the same 10,400 validation drawings. The ViT repairer attends to frozen CLIP text features. The LLaVA repairer uses a frozen LLaVA-OneVision representation to condition a spatial decoder. [Data and corruption protocol](DATASET.md) · [LLaVA architecture](experiment/LLAVA.md)

| Sketch sent to ControlNet | Stroke F1 ↑ | Sketch LPIPS ↓ | Render LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Damaged sketch | 0.4998 | 0.2052 | 0.4110 |
| LLaVA repair | 0.7084 | 0.1025 | 0.3355 |
| Matched ViT repair | **0.7210** | **0.0847** | **0.3143** |

Sketch scores use all 10,400 held-out drawings. Render scores use the 10,105 drawings eligible across all eight rendering conditions after joint safety filtering. Each render is compared with the same-prompt, same-noise render from the intact drawing. The largest gains came from removing extra strokes and repairing mixed damage. Erasure-only stroke F1 changed little, and both models struggled with warps held out from training. [Matched report and paired intervals](runs/vit_matched_test/REPORT.md) · [Matched visual gallery](runs/vit_matched_test/visual_comparison.pdf)

## Run on your own sketch

Follow the setup and training steps to obtain the matched ViT checkpoint and the local model weights. [Reproduction guide](experiment/REPRODUCE.md)

```bash
.venv-experiment/bin/python experiment/repair_sketch.py my_sketch.png "a photo of a bicycle" \
  --model vit --checkpoint runs/vit_repair_80_10_10/best.pt --output runs/my_bicycle
```

The command saves a white-on-black conditioning image to `runs/my_bicycle/repaired.png`. For an input that already has light ink on black, pass `--ink light`. Add `--generate` on a CUDA machine to save the ControlNet render as well. [LLaVA usage](experiment/LLAVA.md#repair-a-user-sketch)

## Repository layout

| Path | Contents |
| --- | --- |
| [`experiment/`](experiment/) | Repair models, training and evaluation, rendering, and experiment reports |
| [`scripts/`](scripts/) | Pilot dataset preparation and validation |
| [`data/`](data/) | Cohort documentation and split summaries |
| [`runs/`](runs/) | Selected metrics, experiment reports, and visual examples |

The dataset builders and model download instructions populate local data and weight directories. Checkpoints, bulk renders, and caches are generated locally.

StrokeShield is a CSEN 342 project by Zak Jacobson and Tom Ngo. Example sketches were contributed by Quick, Draw! players, distributed by Google under CC BY 4.0, and rasterized and corrupted for these experiments. [QuickDraw dataset](https://github.com/googlecreativelab/quickdraw-dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [ControlNet](https://github.com/lllyasviel/ControlNet)
