"""Paired LPIPS v0.1 (AlexNet), averaged within source before bootstrapping.

From project root: .venv-experiment/bin/python -m pip install lpips==0.1.4
.venv-experiment/bin/python experiment/paired_lpips.py
Standard torchvision ImageNet AlexNet weights are fetched on first use.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from photo_cases import METHODS, ROOT, manifest, photo_triplets, save_csv, summaries

ALEX_HASH = '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'


def rgb(path):
    with Image.open(path) as image:
        pixels = np.array(image.convert('RGB'), dtype=np.float32)
    return torch.from_numpy(pixels).permute(2, 0, 1).div_(127.5).sub_(1.0)


def sketch_triplets(root):
    run = root / 'runs/sketch_followup'
    folder = root / 'data/quickdraw_followup'
    for case in manifest(run/'cases.jsonl'):
        name = case['case_id'] + '.png'
        yield ('repaired_sketch', case, '', folder/case['clean'],
               [folder/case['source'], run/'repair/predictions'/name, run/'published/predictions'/name])


@torch.inference_mode()
def main():
    import lpips
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path, default=ROOT/'runs/photo_metrics')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(a.out/'lpips_cache/hub'))
    torch.set_num_threads(4)
    metric = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(a.device).eval()
    alex_weight = Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth'
    with alex_weight.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != ALEX_HASH:
        raise ValueError('Unexpected AlexNet weights checksum')
    calibration = Path(lpips.__file__).parent/'weights/v0.1/alex.pth'
    excluded = []
    records = list(photo_triplets(a.root, excluded)) + list(sketch_triplets(a.root))
    rows = []
    identity_dist = None
    for scope, case, seed, reference, paths in records:
        ref = rgb(reference)
        inputs = torch.stack([rgb(path) for path in paths])
        if inputs.shape[1:] != ref.shape or ref.shape != (3,512,512):
            raise ValueError(f'Unexpected frame size for {reference}')
        x = ref[None].expand(len(paths), -1, -1, -1).to(a.device)
        if identity_dist is None:
            identity_dist = metric(x[:1], x[:1]).item()
            if abs(identity_dist) > 1e-6:
                raise ValueError(f'Self-comparison LPIPS {identity_dist} exceeds tolerance')
        distances = metric(x, inputs.to(a.device)).flatten().tolist()
        for method, path, value in zip(METHODS, paths, distances, strict=True):
            if not np.isfinite(value):
                raise ValueError(f'Invalid LPIPS value for {path}')
            rows.append(dict(scope=scope, source_id=case['id'], case_id=case['case_id'],
                             corruption=case['corruption'], severity=case['severity'],
                             seed=seed, method=method, lpips=value,
                             reference=str(reference.relative_to(a.root)), prediction=str(path.relative_to(a.root))))
    summary = summaries(rows)
    save_csv(a.out/'lpips_per_case.csv', rows)
    save_csv(a.out/'lpips_summary.csv', summary)
    (a.out/'lpips_protocol.json').write_text(json.dumps(dict(
        evaluator='Learned Perceptual Image Patch Similarity, pretrained AlexNet and v0.1 learned weights; lower is closer',
        package='lpips=='+version('lpips'), torchvision=version('torchvision'), torch=torch.__version__,
        source='https://github.com/richzhang/PerceptualSimilarity', paper='https://arxiv.org/abs/1801.03924',
        alexnet_sha256=digest, calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
        preprocessing='PIL RGB -> float32 [−1,1]. Both images retain their stored 512x512 registration and any COCO letterbox bars.',
        generated_photo='COCO photo against generated RGB image. All methods share generation prompt, seed and sampler per triplet.',
        repaired_sketch='Intact human drawings against damaged input, binary proposed repair or unthresholded published grayscale cleanup. Single-channel intensities are repeated in RGB.',
        excluded_photo_triplets=excluded, self_distance=identity_dist, device=a.device,
        aggregation='Average paired observations within original source. Bootstrap these independent source means with replacement (10,000 resamples, seed 342, percentile 95% intervals).',
        interpretation='LPIPS measures perceptual appearance under a particular reference and feature network. Appearance can differ across valid generations. Sketch inputs differ from the image distortions used to train LPIPS.'
    ), indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
