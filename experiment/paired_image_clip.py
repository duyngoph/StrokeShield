"""Compare each generated COCO image to its source photograph in CLIP image space."""
import argparse
from pathlib import Path

from PIL import Image
import torch
from torch.nn.functional import normalize
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from photo_cases import METHODS, ROOT, photo_triplets, save_csv, summaries


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    weights = args.root / 'runs/weights/clip32'
    processor = CLIPImageProcessor.from_pretrained(weights, local_files_only=True)
    model = CLIPVisionModelWithProjection.from_pretrained(weights, local_files_only=True)
    model = model.to(args.device).eval()
    torch.set_num_threads(4)
    excluded = []
    rows = []
    for scope, case, seed, reference, outputs in photo_triplets(args.root, excluded):
        images = []
        for path in [reference, *outputs]:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        inputs = processor(images=images, return_tensors='pt').to(args.device)
        features = normalize(model(**inputs).image_embeds, dim=-1)
        cosines = features[1:] @ features[0]
        if not torch.isfinite(cosines).all():
            raise ValueError(f"Invalid image embedding for {case['case_id']}")
        for method, value in zip(METHODS, cosines.tolist(), strict=True):
            rows.append(dict(scope=scope, source_id=case['id'], case_id=case['case_id'],
                             seed=seed, method=method, image_cosine=value))
    out = args.root / 'runs/photo_metrics'
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / 'semantic_per_case.csv', rows)
    save_csv(out / 'semantic_summary.csv', summaries(rows, metric='image_cosine'))
    print(f'Scored {len(rows)} images. Excluded {len(excluded)} matched triplets.')


if __name__ == '__main__':
    main()
