# Full held-out ControlNet comparison

The run covered all 10,400 test drawings in seven settings (72,800 outputs). The image comparisons include 10,132 matched drawings after joint safety filtering excluded 268 sources. Sketch metrics use all 10,400 drawings.

## Generated images

The paired reference is the frozen ControlNet render from the intact sketch with the same caption and initial noise. QuickDraw provides an intact drawing and has no paired source photograph. FID uses the intact-conditioned synthetic collection. KID averages two source-disjoint folds and can have a negative finite-sample estimate.

| Condition | Render LPIPS ↓ | Image CLIP ↑ | Prompt CLIP ↑ | Contour F1 ↑ | Contour recall ↑ | Predicted aesthetics ↑ | FID ↓ | KID ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla ControlNet | 0.4112 | 0.8944 | 0.2895 | 0.1830 | 0.7093 | 5.4910 | 10.32 | 0.00298 |
| LLaVA sketch decoder | 0.3355 | 0.9207 | 0.2924 | 0.1926 | 0.7032 | 5.6494 | 3.31 | 0.00001 |
| Pilot ViT | 0.4008 | 0.9036 | 0.2917 | 0.1903 | 0.6884 | 5.5998 | 4.31 | 0.00014 |
| Closing and thinning | 0.4319 | 0.8886 | 0.2889 | 0.1887 | 0.7091 | 5.4695 | 9.46 | 0.00232 |
| Sketch Simplification (2016) | 0.4800 | 0.8768 | 0.2887 | 0.1997 | 0.7365 | 5.4772 | 12.02 | 0.00367 |
| Mastering Sketching (2018) | 0.4676 | 0.8793 | 0.2882 | 0.1828 | 0.6855 | 5.4567 | 10.80 | 0.00276 |
| Intact reference | 0.0000 | 1.0000 | 0.2928 | 0.2022 | 0.7352 | 5.6430 | 0.00 | -0.00004 |

## LLaVA compared with vanilla ControlNet

Differences are LLaVA minus vanilla. The percentile intervals use paired resampling by drawing.

| Metric | Difference | 95% interval | Interval direction |
| --- | --- | --- | --- |
| Render LPIPS ↓ | -0.0757 | -0.0785 to -0.0729 | lower with LLaVA |
| Image CLIP ↑ | +0.0263 | +0.0252 to +0.0274 | higher with LLaVA |
| Prompt CLIP ↑ | +0.0030 | +0.0027 to +0.0032 | higher with LLaVA |
| Contour F1 ↑ | +0.0096 | +0.0080 to +0.0111 | higher with LLaVA |
| Contour recall ↑ | -0.0061 | -0.0084 to -0.0041 | lower with LLaVA |
| Predicted aesthetics ↑ | +0.1584 | +0.1471 to +0.1691 | higher with LLaVA |

## Generated images by type of sketch damage

Each mean gives equal weight to each matched drawing and pools the three severities of each damage type. The LPIPS difference is LLaVA minus vanilla. A negative value indicates a closer match to the intact-conditioned render.

| Sketch input | Matched drawings | Vanilla LPIPS ↓ | LLaVA LPIPS ↓ | LPIPS difference | Vanilla contour F1 ↑ | LLaVA contour F1 ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Intact | 788 | 0.0000 | 0.0520 | +0.0520 | 0.2048 | 0.2058 |
| Erased strokes | 2,344 | 0.2633 | 0.2522 | -0.0110 | 0.2009 | 0.1974 |
| Extra strokes | 2,337 | 0.5413 | 0.3637 | -0.1776 | 0.1880 | 0.2098 |
| Mixed damage | 2,337 | 0.5556 | 0.3969 | -0.1587 | 0.1815 | 0.2052 |
| Warped strokes | 2,326 | 0.4236 | 0.4254 | +0.0019 | 0.1539 | 0.1532 |

The largest observed mean LPIPS reduction among damaged inputs was 0.1776 (extra strokes). On intact inputs, sketch repair increased mean LPIPS by 0.0520.

## LLaVA compared with other repair methods

Each entry is the mean paired difference (LLaVA minus the listed method) with its 95% interval. Lower LPIPS means a closer match to the intact-conditioned render. Higher contour F1 means generated image edges match the intact drawing more closely.

| Comparator | Render LPIPS difference [95% interval] | Contour F1 difference [95% interval] |
| --- | --- | --- |
| Pilot ViT | -0.0653 [-0.0678, -0.0628] | +0.0023 [+0.0008, +0.0037] |
| Closing and thinning | -0.0964 [-0.0994, -0.0935] | +0.0039 [+0.0023, +0.0055] |
| Sketch Simplification (2016) | -0.1445 [-0.1477, -0.1412] | -0.0071 [-0.0090, -0.0052] |
| Mastering Sketching (2018) | -0.1321 [-0.1353, -0.1288] | +0.0097 [+0.0081, +0.0115] |

## Sketch recovery

| Condition | Stroke F1 ↑ | F1 within 2 px ↑ | Sketch LPIPS ↓ | Extra ink removed ↑ | Missing ink recovered ↑ | Surviving ink kept ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla ControlNet | 0.4998 | 0.6331 | 0.2052 | 0.0000 | 0.0000 | 1.0000 |
| LLaVA sketch decoder | 0.7084 | 0.8345 | 0.1025 | 0.8568 | 0.0416 | 0.9308 |
| Pilot ViT | 0.6138 | 0.7595 | 0.1579 | 0.8355 | 0.0157 | 0.8018 |
| Closing and thinning | 0.5623 | 0.7200 | 0.2002 | 0.6297 | 0.0108 | 0.8885 |
| Sketch Simplification (2016) | 0.4605 | 0.6479 | 0.2086 | 0.0636 | 0.0362 | 0.9619 |
| Mastering Sketching (2018) | 0.4293 | 0.6828 | 0.2396 | 0.2059 | 0.0807 | 0.9514 |

## Comparison with the earlier panel

The 260-drawing panel is a subset of the full test set. Scored counts reflect joint safety exclusions.

| Cohort | Scored | Vanilla LPIPS ↓ | LLaVA LPIPS ↓ | Vanilla contour F1 ↑ | LLaVA contour F1 ↑ |
| --- | --- | --- | --- | --- | --- |
| Full test | 10,132 | 0.4112 | 0.3355 | 0.1830 | 0.1926 |
| Original 260 panel | 254 | 0.4091 | 0.3426 | 0.1794 | 0.1852 |

[Protocol and exclusions](protocol.json) · [All paired intervals](paired.csv) · [Sketch metrics by damage](../sketch_summary.csv) · [Sketch paired intervals](../sketch_paired.csv) · [Sketch figure](../sketch_by_damage.png) · [Original panel](../generation_metrics_panel/summary.csv)
