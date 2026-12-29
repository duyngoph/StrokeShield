# Matched full-cohort ViT and LLaVA sketch repair

Both models trained on the same 83,200 QuickDraw sources and used the same 10,400 validation drawings to choose their checkpoint and threshold. The selected ViT checkpoint was epoch 2 at threshold 0.40. The original pilot is listed separately. The two full-cohort systems use different pretrained components and architectures.

All 10,400 held-out sources received a ViT repair and ControlNet render. The image metrics use 10,105 sources after the union of safety flags across eight settings excluded 295. Each source shares its prompt and initial noise across methods. The reference is the ControlNet render from the intact sketch. FID and KID were recomputed on this same intersection for every arm.

## Generated images

| Condition | LPIPS ↓ | FID ↓ | KID ↓ | Image CLIP ↑ | Contour F1 ↑ |
| --- | --- | --- | --- | --- | --- |
| Vanilla ControlNet | 0.4110 | 10.30 | 0.002964 | 0.8945 | 0.1829 |
| LLaVA sketch decoder | 0.3355 | 3.32 | 0.000011 | 0.9207 | 0.1924 |
| Pilot ViT (1,200 training drawings) | 0.4007 | 4.31 | 0.000149 | 0.9036 | 0.1901 |
| Sketch Simplification (2016) | 0.4799 | 12.00 | 0.003655 | 0.8768 | 0.1995 |
| Mastering Sketching (2018) | 0.4676 | 10.79 | 0.002760 | 0.8793 | 0.1826 |
| Closing and thinning | 0.4318 | 9.44 | 0.002283 | 0.8886 | 0.1886 |
| Intact reference | 0.0000 | 0.00 | -0.000038 | 1.0000 | 0.2021 |
| Matched ViT (83,200 training drawings) | 0.3143 | 3.14 | -0.000011 | 0.9259 | 0.1914 |

## Sketch recovery on all 10,400 drawings

| Condition | Stroke F1 ↑ | F1 within 2 px ↑ | Sketch LPIPS ↓ | Missing ink recovered ↑ | Extra ink removed ↑ |
| --- | --- | --- | --- | --- | --- |
| Vanilla ControlNet | 0.4998 | 0.6331 | 0.2052 | 0.0000 | 0.0000 |
| LLaVA sketch decoder | 0.7084 | 0.8345 | 0.1025 | 0.0416 | 0.8568 |
| Pilot ViT (1,200 training drawings) | 0.6138 | 0.7595 | 0.1579 | 0.0157 | 0.8355 |
| Sketch Simplification (2016) | 0.4605 | 0.6479 | 0.2086 | 0.0362 | 0.0636 |
| Mastering Sketching (2018) | 0.4293 | 0.6828 | 0.2396 | 0.0807 | 0.2059 |
| Closing and thinning | 0.5623 | 0.7200 | 0.2002 | 0.0108 | 0.6297 |
| Matched ViT (83,200 training drawings) | 0.7210 | 0.8474 | 0.0847 | 0.0483 | 0.8662 |

## Paired differences between the matched models

Differences use matched ViT minus LLaVA. The intervals use 2,000 paired bootstrap resamples.

| Measurement | Metric | Difference | 95% interval |
| --- | --- | --- | --- |
| Sketch | stroke_f1 | +0.0126 | +0.0120 to +0.0132 |
| Sketch | stroke_f1_tol2 | +0.0129 | +0.0123 to +0.0135 |
| Sketch | lpips | -0.0178 | -0.0186 to -0.0170 |
| Render | lpips_to_clean_render | -0.0212 | -0.0230 to -0.0191 |
| Render | image_cosine_to_clean_render | +0.0052 | +0.0045 to +0.0058 |
| Render | prompt_cosine | +0.0003 | +0.0001 to +0.0005 |
| Render | generated_contour_f1 | -0.0010 | -0.0021 to +0.0001 |
| Render | clean_contour_recall | -0.0056 | -0.0072 to -0.0039 |
| Render | predicted_aesthetics | +0.0086 | +0.0008 to +0.0171 |

[Image scores](image_metrics/summary.csv) · [Sketch scores by damage](sketch_summary.csv) · [Safety exclusions](image_metrics/protocol.json)
