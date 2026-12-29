# How closely do the generations match their source photographs?

The COCO-trained repairer reduced paired LPIPS from **0.6350 to 0.6131** when its output was passed to ControlNet. The generated scenes were perceptually closer to their original photos on this pilot. Average image-to-image CLIP cosine also rose, but its paired interval includes zero. Evidence for improved semantic preservation over direct conditioning is inconclusive.

## Generated photos on 12 held-out COCO sources

Each source photograph supplied a caption and a Canny condition with one prespecified corruption. We compared three ways to supply that condition to the same frozen Stable Diffusion and Canny ControlNet. All methods shared the same prompt and noise seed for each comparison. Each method produced 24 images across two seeds per source. All 72 photo generations passed the pipeline filter. The proposed repairer in this table trained on 2,000 COCO photo sources. [Case manifest](../runs/cases.jsonl)

LPIPS and CLIP use each generation's matching source photograph. FID and KID in the table use an independent reference pool of 238 other held-out COCO photographs.

| Condition sent to ControlNet | Paired LPIPS ↓ | Paired image CLIP cosine ↑ | FID ↓ | KID ↓, unscaled |
|---|---:|---:|---:|---:|
| Corrupted condition directly | 0.6350 | 0.7831 | 351.71 | 0.01332 |
| Proposed prompt-guided repair | 0.6131 | 0.7942 | 347.65 | 0.01536 |
| Simo-Serra et al. published cleanup | 0.7003 | 0.7579 | 351.69 | 0.01735 |

**Paired comparisons.** LPIPS-Alex v0.1 scores the perceptual resemblance of each generation to the exact source photo at the stored 512 × 512 resolution. We also embed both images with the frozen CLIP ViT-B/32 image encoder and compare their normalized embeddings. This second measure tests whether scene content is similar in CLIP's feature space. It complements the prompt-to-image CLIP score in the original experiment. Layout, color, texture, and background can legitimately differ from the single reference. [LPIPS](https://richzhang.github.io/PerceptualSimilarity/) · [CLIP](https://proceedings.mlr.press/v139/radford21a.html)

We averaged seeds within each source, then bootstrapped paired source differences with 10,000 resamples. Against direct conditioning, proposed repair changed LPIPS by **−0.0219** (95% interval **−0.0401 to −0.0061**) and image cosine by **+0.0111** (**−0.0037 to +0.0257**). Against published cleanup, the corresponding differences were −0.0872 (−0.1115 to −0.0647) and +0.0363 (+0.0138 to +0.0631). [LPIPS results and intervals](../runs/photo_metrics/lpips_summary.csv) · [Image cosine results and intervals](../runs/photo_metrics/semantic_summary.csv)

**Distribution comparisons.** FID and KID compare collections of Inception features. Shuffling which generation is assigned to which source leaves these scores unchanged. We excluded the 12 conditioning sources from the 250-photo COCO test split to form the 238-photo reference pool. We scored 12 generations per method separately for each seed, then averaged the scores. For KID, we sampled 100 reference subsets of 12 using the same selections for all methods. Proposed repair had the lowest average FID and raw conditioning had the lowest KID. With only 12 generated samples per seed, each 2,048-dimensional generated covariance has rank at most 11. The small sample and finite-sample FID bias limit conclusions about population-level quality. [Per-seed measurements](../runs/photo_metrics/distribution_disjoint_per_run.csv) · [Reference membership and settings](../runs/photo_metrics/distribution_disjoint_protocol.json) · [FID](https://papers.nips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html) · [Finite-sample FID bias](https://arxiv.org/abs/1911.07023) · [KID](https://arxiv.org/abs/1801.01401)

We also computed FID and KID using exactly the 12 source photos as the real pool. In raw, proposed, published order, FID was 200.27, 181.46, 236.89 and KID was −0.03206, −0.03682, −0.02279. The standard finite-sample KID estimator can be negative. Its cross-set term in this calculation includes the closely related source and generated images. The change in KID ranking illustrates the sensitivity to reference selection on this pilot. Absolute scores from the two reference protocols use different populations and sample counts. [Matched-source measurements](../runs/photo_metrics/distribution_per_run.csv) · [Estimator settings](../runs/photo_metrics/distribution_protocol.json)

## Repaired hand drawings on 24 held-out QuickDraw sources

The separate human-sketch model trained on 1,200 drawings. QuickDraw provides an intact sketch for each damaged input. Its generated photographs have no paired real photograph. We measured LPIPS from each **conditioning sketch** to the **intact drawing** at full resolution. This is a supplementary perceptual measure on line art. Stroke F1 and contour recall directly measure the repair's effect on the drawing. [Pilot repair and generation metrics](RESULTS.md)

| Comparison with the intact sketch | LPIPS ↓ |
|---|---:|
| Corrupted drawing | 0.1774 |
| Proposed repair | 0.1078 |
| Published cleanup | 0.1841 |

Compared with the corrupted sketch, the proposed repair reduced LPIPS by 0.0696 (paired 95% interval 0.0350 to 0.1088). The published model's grayscale predictions were evaluated at their original intensities. [Per-example scores, paths and references](../runs/photo_metrics/lpips_per_case.csv) · [LPIPS settings and model hashes](../runs/photo_metrics/lpips_protocol.json)

## Reproduce the measurements

From the project root, use the experiment environment with the dependencies in [requirements.txt](requirements.txt), the saved generations, their metadata, and the pretrained weights. The CLIP image encoder uses the pinned local checkpoint fetched by [download_generation.py](download_generation.py).

```bash
.venv-experiment/bin/python experiment/paired_lpips.py
.venv-experiment/bin/python experiment/paired_image_clip.py
.venv-experiment/bin/python experiment/photo_distribution.py
.venv-experiment/bin/python experiment/photo_distribution.py --reference-manifest data/sketch_repair_v1/test.jsonl
```
