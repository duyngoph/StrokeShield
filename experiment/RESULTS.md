# Does prompt-guided sketch repair improve ControlNet generation?

**Training on human drawings improved sketch recovery. The generated images showed comparable prompt alignment and aesthetic scores, and the published cleanup baseline achieved the best generated contour F1.** These are measured pilot results. The human-sketch checkpoint used 1,200 training drawings.

The subsequent LLaVA sketch decoder was fitted on 83,200 drawings and validated on 10,400. Its measurements are in the [full-cohort sketch-repair report](LLAVA.md).

## Three-way comparison on hand drawings

Twenty-four fresh QuickDraw drawings were each rendered three ways with the same prompt, initial noise, Stable Diffusion 1.5 and Scribble ControlNet v1.1. Six drawings represented each corruption family. All 72 images were scored. Higher values indicate better performance on each metric.

| Condition sent to ControlNet | Repaired sketch F1 | Generated contour F1 | Reference contour recall | CLIP prompt cosine | LAION aesthetic prediction |
|---|---:|---:|---:|---:|---:|
| Damaged drawing directly | 0.651 | 0.231 | 0.799 | 0.287 | 5.281 |
| Proposed prompt-guided repair | **0.722** | 0.234 | 0.742 | 0.283 | 5.263 |
| Simo-Serra et al. sketch simplification | 0.643 | **0.274** | **0.809** | 0.279 | 5.269 |

The proposed model gained 0.071 in exact sketch F1 versus raw input (paired 95% bootstrap interval 0.030 to 0.116). Its generated contour F1 changed by only +0.003 (−0.042 to +0.050). Its reference contour recall fell by 0.057. Predicted aesthetic quality and prompt cosine differences versus raw input also had intervals spanning zero. Relative to published cleanup, the proposed model's generated contour F1 was 0.040 lower (−0.080 to −0.001). Source-level sample sizes are small and these are exploratory comparisons. Automated aesthetics and text alignment capture different things from a human preference rating.

The side-by-side airplane example shows why the per-case results matter. A stray angular line below the plane becomes an aircraft surface in the raw generation. The proposed model removes the line and the corresponding surface disappears, although gaps remain in the sketch. This individual success coexists with weak average gains on the generated-image metrics. [Example](../runs/sketch_followup/comparison/example_quickdraw.jpg) · [Per-drawing plot](../runs/sketch_followup/comparison/quality.png) · [Measurements](../runs/sketch_followup/comparison/per_case.csv) · [Paired intervals](../runs/sketch_followup/comparison/paired_differences.csv)

## Does the text help?

The intermediate repair evaluation covered **all 936 variants of 72 held-out human drawings**. Each source contributed its intact drawing and three severities for each of four corruption types. The resampling unit for the uncertainty intervals was the drawing. The separately trained image-only model used the same architecture, data, updates and validation procedure.

| Repair input | Mean sketch F1 |
|---|---:|
| Damaged sketch directly | 0.6729 |
| Proposed repair, correct prompt | 0.7455 |
| Same weights, empty prompt | 0.7490 |
| Same weights, wrong category prompt | 0.7161 |
| Separately trained image-only repair | **0.7498** |

A wrong category degraded the proposed model relative to the correct category by 0.0295 F1. The image-only model still slightly outperformed correct-prompt repair by 0.0043 F1 (paired 95% interval 0.0006 to 0.0083). The model responds to text, but these experiments support learned sketch cleanup more strongly than a benefit from adding text. The six class-name prompts provide little information about pose or where missing strokes belong.

On extra-stroke-only inputs the proposed model removed 72.7% of added ink. On erasure-only inputs it restored 16.3% of missing ink. On the held-out spatial warps it restored roughly 0.1% of displaced missing ink. These rates are exact pixel measures relative to the pre-corruption drawing. [Full-set summaries](../runs/sketch_followup/full_repair_eval/summary.csv) · [Source-level intervals](../runs/sketch_followup/full_repair_eval/paired.csv)

## Initial test of transfer from photo edges

The [photo-reference evaluation](PHOTO_METRICS.md) adds FID, KID, paired LPIPS and paired image-to-image CLIP on the COCO generations, plus intact-to-repaired sketch LPIPS on the human-drawing follow-up.

The first model trained on Canny edges from 2,000 COCO photos. It improved held-out COCO sketch F1 from 0.727 to 0.768, but on 12 previously unseen human drawings F1 fell from 0.637 to 0.005. The first pipeline therefore offered nearly empty conditioning on the hand drawings. The follow-up used new drawings disjoint from those 12, the other 588 external drawings, and its own train/validation splits.

| Domain and method | Sketch F1 | Generated contour F1 | Prompt cosine | Predicted aesthetics |
|---|---:|---:|---:|---:|
| COCO, damaged | 0.727 | 0.779 | 0.311 | 5.614 |
| COCO, proposed | 0.768 | 0.805 | 0.311 | 5.732 |
| COCO, published | 0.486 | 0.696 | 0.304 | 5.386 |
| Human sketches, damaged | 0.637 | 0.228 | 0.287 | 5.230 |
| Human sketches, proposed | 0.005 | 0.125 | 0.290 | 5.470 |
| Human sketches, published | 0.629 | 0.270 | 0.287 | 5.259 |

This first experiment generated 144 images across 24 cases and two seeds. The pipeline filtered one published-arm output on the first seed, so that entire triplet was excluded from that seed's image metrics. Its second-seed triplet was usable. The averages weight each source equally after averaging its available paired seeds. The follow-up added 72 generated images and had no filtered cases. [Original results](../runs/comparison/summary.csv)

## Scope and reproducibility

The corruption process simulates erasures, straight accidental marks and smooth warps. Ground truth is the intact human drawing; stylistic roughness in the original drawing is preserved. The proposed repairer saw examples from this corruption process in training. The published comparator used the authors’ pretrained model for cleaning rough sketches without fine-tuning. These results apply to this damage distribution, these categories and these ControlNet settings. Human preference ratings remain uncollected. [Authors’ published baseline](https://esslab.jp/~ess/en/research/sketch/) · [Run instructions and metrics](README.md)
