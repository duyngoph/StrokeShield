# Held-out comparison of sketch repair for ControlNet

The DGX Spark follow-up trained the ViT on the same 83,200 drawings, 10,400 validation drawings and 7,800 updates as LLaVA. This changed the ranking. The matched ViT reached 0.7210 test sketch F1, ahead of LLaVA at 0.7084 and the 1,200-drawing ViT pilot at 0.6138. On the 10,105 drawings eligible across all eight generation conditions, mean render LPIPS was 0.3143 with matched ViT, 0.3355 with LLaVA and 0.4110 with vanilla ControlNet. The ViT’s largest render LPIPS advantage over LLaVA was on extra strokes (0.3155 versus 0.3638), followed by mixed damage (0.3605 versus 0.3969). [Matched experiment and paired intervals](../runs/vit_matched_test/REPORT.md) · [Matched visual gallery](../runs/vit_matched_test/visual_comparison.pdf) · [ViT training history](../runs/vit_repair_80_10_10/training.json)

## Original seven-condition comparison

The full run generated 72,800 images across all 10,400 test drawings. The downstream comparison includes 10,132 drawings after joint safety filtering. The LLaVA decoder reduced mean generated-image LPIPS from 0.4112 with vanilla ControlNet to 0.3355, with its largest gains on extra strokes and mixed damage. Its generated contour F1 improved by 0.0096 (95% paired interval 0.0080 to 0.0111). The 2016 Sketch Simplification model had the highest contour F1 among the six methods. [Full results and breakdown by damage](../runs/llava_test_comparison/generation_metrics_test_cases/REPORT.md)

## Sketch recovery on all 10,400 test drawings

| Condition | Mean stroke F1 ↑ | Stroke F1 within 2 px ↑ | LPIPS to the intact sketch ↓ | Extra ink removed ↑ | Missing ink recovered ↑ |
|---|---:|---:|---:|---:|---:|
| Damaged input | 0.4998 | 0.6331 | 0.2052 | 0.0% | 0.0% |
| LLaVA sketch decoder | **0.7084** | **0.8345** | **0.1025** | **85.7%** | 4.2% |
| Pilot ViT repairer | 0.6138 | 0.7595 | 0.1579 | 83.6% | 1.6% |
| Closing and thinning | 0.5623 | 0.7200 | 0.2002 | 63.0% | 1.1% |
| Sketch Simplification, 2016 | 0.4605 | 0.6479 | 0.2086 | 6.4% | 3.6% |
| Mastering Sketching, 2018 | 0.4293 | 0.6828 | 0.2396 | 20.6% | **8.1%** |

On the same drawings, LLaVA improved stroke F1 over raw input by **0.2085** (95% paired bootstrap interval 0.2039 to 0.2131) and reduced sketch LPIPS by **0.1027** (0.1003 to 0.1049). The main gain was on drawings with extra ink, where F1 rose from 0.4110 to 0.8825. On mixed damage it rose from 0.3684 to 0.8003. Erasures alone changed from 0.9069 to 0.9065, and warps from 0.1463 to 0.1481. The 2018 model recovered the largest fraction of missing ink, but left substantially more stray ink. Exact F1 rewards pixel registration, while the tolerant score allows a stylistically shifted line to count. [Full results by corruption](../runs/llava_test_comparison/sketch_summary.csv) · [Paired uncertainty estimates](../runs/llava_test_comparison/sketch_paired.csv)

LLaVA beat raw stroke F1 on 2,389 of 2,400 extra-stroke drawings and 2,395 of 2,400 mixed-damage drawings. Erasure-only drawings split almost evenly, with 1,189 improvements and 1,208 declines.

![Stroke F1 on the full test set by method and damage type](../runs/llava_test_comparison/sketch_by_damage.png)

## Matched ControlNet generations on the original 260-drawing panel

We selected 260 test drawings before rendering, one per category and damage condition, and produced 1,820 outputs across the six deployable settings and the intact-input reference. All settings shared each drawing's prompt and exact starting noise. Six drawings had a safety-filtered output in at least one setting, leaving **254 jointly scored drawings**. A clean-conditioned render is a synthetic reference. The directly observed ground truth is the intact sketch. [Safety exclusions and metric settings](../runs/llava_test_comparison/generation_metrics_panel/protocol.json)

| Condition | Render LPIPS ↓ | Render image CLIP ↑ | Contour F1 ↑ | Prompt CLIP ↑ | FID ↓ | KID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla ControlNet | 0.4091 | 0.9000 | 0.1794 | 0.2906 | 76.82 | 0.00184 |
| LLaVA sketch decoder | **0.3426** | **0.9223** | 0.1852 | **0.2928** | **60.39** | −0.00141 |
| Pilot ViT repairer | 0.4019 | 0.9081 | 0.1829 | 0.2921 | 68.65 | **−0.00156** |
| Closing and thinning | 0.4304 | 0.8895 | 0.1869 | 0.2892 | 76.83 | 0.00063 |
| Sketch Simplification, 2016 | 0.4807 | 0.8853 | **0.1911** | 0.2907 | 85.58 | 0.00227 |
| Mastering Sketching, 2018 | 0.4714 | 0.8791 | 0.1758 | 0.2884 | 84.49 | 0.00176 |

Against vanilla ControlNet, LLaVA reduced paired render LPIPS by **0.0665** (95% interval 0.0476 to 0.0860) and improved image-to-image CLIP cosine by **0.0223** (0.0157 to 0.0290). On extra-stroke drawings, LPIPS fell from 0.5542 to 0.3801, and on mixed damage from 0.5353 to 0.3874. Erasure-only results were nearly identical, 0.2560 versus 0.2568. Applying the repairer to already intact drawings increased LPIPS from 0 to 0.0859.

The 2016 cleanup model had the highest observed generated contour F1. LLaVA's contour F1 gain over vanilla was only +0.0059 (−0.0012 to +0.0133). Small negative KID estimates can occur with finite samples. FID is sample-size dependent, and the synthetic comparison here measures distributional resemblance to clean-input renders. [Complete image metrics](../runs/llava_test_comparison/generation_metrics_panel/summary.csv) · [Paired intervals](../runs/llava_test_comparison/generation_metrics_panel/paired.csv)

In a prespecified apple example, the raw drawing's stray lines became long marks across the fruit. The LLaVA condition removed the lines, and the marks disappeared from its same-seed render. The gallery shows all seven settings on one prespecified eligible drawing per damage and severity. [Apple comparison](../runs/llava_test_comparison/generation_metrics_panel/example_mixed.jpg)

## Test design

The held-out partition contains **10,400 unique QuickDraw drawings** from 20 categories. Each drawing contributes one fixed test case. Each category contributes 40 drawings to each of 13 conditions comprising intact input and three severities each of erasure, extra strokes, mixed damage and warp. Warp was absent from LLaVA training. The test has zero overlapping source IDs or stored intact raster digests with the full-cohort training and validation partitions. The same checks found zero overlap with the earlier pilot repairer's training, validation or test drawings. The preparation script writes the split checks to `test_cohort.json` and the pilot overlap checks to `prior_run_overlap.json`.

| Input to frozen Scribble ControlNet | How the condition was obtained |
|---|---|
| Vanilla ControlNet | Feed the damaged sketch directly to ControlNet. |
| LLaVA sketch decoder | Frozen LLaVA-OneVision plus the epoch-two QuickDraw repair decoder. Use the validation-selected probability threshold of 0.40. |
| Pilot ViT repairer | Earlier prompt-conditioned repair model trained on 1,200 QuickDraw sketches, using its own validation-selected threshold. Upsample the common input to its 512-pixel inference resolution and average predicted probabilities back to the common grid before thresholding. |
| Sketch Simplification, 2016 | Authors' pretrained network trained on paired rough and clean sketches with a mean-squared-error objective. |
| Mastering Sketching, 2018 | Authors' pretrained network trained with an adversarial objective and additional unpaired sketches. |
| Closing and thinning | A fixed 3 × 3 morphological closing joins short gaps. Zhang–Suen thinning reduces thick strokes to centerlines. |
| Intact reference | Generate from the original intact sketch and the same prompt and noise seed. This reference uses information unavailable to a repairer. |

The learned methods use their saved weights, and none receives the clean sketch or damage mask as input. The two Simo-Serra networks preserve grayscale confidence for diffusion and perceptual scoring. Their stroke masks use a fixed intensity threshold of 128/255. All methods use the same 256 × 256 damaged input. The training data and objectives differ, so comparisons describe the deployed systems. [LLaVA training](LLAVA.md) · [2016 Sketch Simplification](https://esslab.jp/~ess/en/research/sketch/) · [2018 Mastering Sketching](https://esslab.jp/~ess/en/research/sketch_master/) · [Thinning algorithm](https://doi.org/10.1145/357994.358023)

## Two kinds of measurement

For **sketch recovery**, every available output pixel can be compared to the actual intact drawing. Exact stroke F1 averages the per-drawing F1 scores. The tolerant score allows a two-pixel displacement. LPIPS-Alex v0.1 compares registered 256 × 256 drawings. Per-corruption scores show which types of damage a method handles. [LPIPS](https://richzhang.github.io/PerceptualSimilarity/)

For **generated images**, a QuickDraw source supplies no corresponding photograph. The same frozen Stable Diffusion 1.5 and Scribble ControlNet render each method at 512 × 512 with 15 UniPC steps, guidance 7.5 and control strength 1.0. The prompt and initial noise tensor are identical across methods for each source. Sketch conditions are enlarged using nearest-neighbor interpolation. Sources flagged in any arm are excluded jointly from image-quality comparisons and counted in the protocol.

Photo LPIPS and image-to-image CLIP measure resemblance to the rendering generated from the intact sketch. Generated contour F1 compares Canny contours in the rendered image directly with the original drawing, with three-pixel tolerance at 512 × 512. Prompt CLIP measures text alignment. FID compares the generated feature distribution with the intact-condition render distribution. KID uses category-stratified, source-disjoint halves and averages the two directions, preventing a generated image from sharing a source with a reference image within each KID calculation. These references measure the effect of sketch damage on the generator. A claim about photorealism or human preference would require additional evidence. [Clean-FID](https://github.com/GaParmar/clean-fid)

## Reproduction

Run the commands from the project root in the existing experiment environment with the saved LLaVA and ViT weights. The published-model loader verifies the authors' checkpoint digests. The first two repair partitions produce the held-out sketch conditions and raw measurements. Running the renderer a second time verifies and reuses completed images. The default generation manifest is a fixed 260-case panel with one source per category and damage condition.

```bash
mkdir -p runs/published/weights
curl -fL https://esslab.jp/~ess/data/sketch_mse.t7 -o runs/published/weights/sketch_mse.t7
curl -fL https://esslab.jp/~ess/data/sketch_gan.t7 -o runs/published/weights/sketch_gan.t7
.venv-experiment/bin/python experiment/prepare_llava_test.py
.venv-experiment/bin/python experiment/test_sketch_repairs.py panel
.venv-experiment/bin/python experiment/test_sketch_repairs.py remainder
.venv-experiment/bin/python experiment/test_sketch_repairs.py summarize
.venv-experiment/bin/python experiment/plot_test_sketch_damage.py
.venv-experiment/bin/python experiment/generate_llava_test.py --batch-size 1
.venv-experiment/bin/python experiment/score_test_generations.py
.venv-experiment/bin/python experiment/compare_test_gallery.py
```

### Full 10,400-drawing generation comparison

The full run uses the same prompts, seeds, model settings and seven conditions as the panel. It targets 72,800 verified outputs. Drawings flagged by the diffusion safety checker in any condition count toward generation coverage and are excluded across all methods for scoring.

To start or resume this run from the project root, use the same command after an interruption.

```bash
.venv-experiment/bin/python -u experiment/run_full_test.py --chunk-size 100
```

The runner groups the frozen manifest into 104 chunks of 100 drawings. It reuses verified images from the panel and any interrupted chunks. Each finished chunk gets a verification receipt. The status file records the active chunk, its detailed progress file and the number of drawings verified across all seven conditions. The runner writes status to `runs/llava_test_comparison/full_run/status.json` and reads the generated `test_cases.jsonl` manifest.

After generation, the runner scores the eligible test drawings, builds the gallery and writes the full report. It checkpoints the paired metrics and Inception features every 48 eligible drawings and saves FID and KID as each method finishes. The generation table above is the original panel result. [Completed full-test report](../runs/llava_test_comparison/generation_metrics_test_cases/REPORT.md)
