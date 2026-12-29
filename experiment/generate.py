"""Render and score exactly matched SD1.5+ControlNet outputs from the frozen cases manifest."""
import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path
import time

import torch
from PIL import Image
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
from transformers import CLIPModel, CLIPProcessor
from download_generation import MODELS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/sketch_repair_v1'
RUNS = ROOT / 'runs'
WEIGHTS = RUNS / 'weights'
OUT = RUNS / 'generation'
ARMS = ('raw', 'proposed', 'published')


def condition_path(row, arm, data, runs):
    if arm == 'raw':
        return data / row['source']
    method_dir = 'repair' if arm == 'proposed' else 'published'
    return runs / method_dir / 'predictions' / f"{row['case_id']}.png"


def pipeline(control_name):
    control = ControlNetModel.from_pretrained(WEIGHTS / control_name, variant='fp16',
                                             torch_dtype=torch.float16, local_files_only=True)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        WEIGHTS / 'sd15', controlnet=control, variant='fp16', torch_dtype=torch.float16,
        use_safetensors=True, local_files_only=True)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to('cuda')


def atomic_text(path, content):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(content)
    tmp.replace(path)


@torch.inference_mode()
def render(rows, arms, steps, out, data, runs):
    for arm in arms:
        (out / arm).mkdir(parents=True, exist_ok=True)
    for control_name in ('canny', 'scribble'):
        pipe = None
        for arm, row in product(arms, rows):
            name = {'coco2017': 'canny', 'quickdraw': 'scribble'}[row['dataset']]
            if name != control_name:
                continue
            ident = row['case_id']
            source = condition_path(row, arm, data, runs)
            cond_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            settings = dict(case_id=ident, arm=arm, seed=row['generation_seed'],
                            prompt=row['prompt'], steps=steps, guidance_scale=7.5,
                            control_scale=1.0, condition_sha256=cond_sha, resolution=512,
                            scheduler='UniPCMultistepScheduler', control=name,
                            sd_revision=MODELS['sd15'][1], control_revision=MODELS[name][1],
                            torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
            folder = out / arm
            output = folder / f'{ident}.png'
            metadata = folder / f'{ident}.json'
            if output.exists() and metadata.exists():
                old = json.loads(metadata.read_text())
                if old['settings'] == settings and hashlib.sha256(output.read_bytes()).hexdigest() == old['png_sha256']:
                    continue
            if pipe is None:
                pipe = pipeline(name)
            with Image.open(source) as img:
                condition = img.convert('RGB')
                if condition.size != (512, 512):
                    raise ValueError(f'{source}: expected 512x512')
            # CPU generator creates the same starting latents across arms.
            generator = torch.Generator(device='cpu').manual_seed(row['generation_seed'])
            start = time.monotonic()
            result = pipe(prompt=row['prompt'], image=condition, generator=generator,
                          num_inference_steps=steps, height=512, width=512,
                          guidance_scale=7.5, controlnet_conditioning_scale=1.0)
            tmp = output.with_suffix('.part.png')
            result.images[0].save(tmp)
            tmp.replace(output)
            atomic_text(metadata, json.dumps(dict(settings=settings, safety_flag=bool(result.nsfw_content_detected[0]),
                                                  png_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                                                  inference_seconds=time.monotonic()-start), indent=2))
            print(f'{arm}: {ident}, {time.monotonic()-start:.1f}s', flush=True)
        del pipe
        torch.cuda.empty_cache()


@torch.inference_mode()
def score(rows, arm, folder_root):
    processor = CLIPProcessor.from_pretrained(WEIGHTS / 'clip32', local_files_only=True,
                                               use_fast=False)
    model = CLIPModel.from_pretrained(WEIGHTS / 'clip32', torch_dtype=torch.float32,
                                      local_files_only=True).eval().to('cuda')
    aesthetic = torch.nn.Linear(512, 1)
    aesthetic.load_state_dict(torch.load(WEIGHTS / 'laion_aesthetic_b32.pth', weights_only=True))
    aesthetic.eval().to('cuda')
    path = folder_root / f'scores_{arm}.csv'
    tmp = path.with_suffix('.part.csv')
    with tmp.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['case_id', 'arm', 'clip_cosine', 'aesthetic_score', 'safety_flag'])
        writer.writeheader()
        for row in rows:
            ident = row['case_id']
            folder = folder_root / arm
            flagged = json.loads((folder / f'{ident}.json').read_text())['safety_flag']
            cosine = aesthetics = float('nan')
            if not flagged:
                with Image.open(folder / f'{ident}.png') as image:
                    inputs = processor(text=[row['prompt']], images=image.convert('RGB'),
                                       padding=True, truncation=True, max_length=77,
                                       return_tensors='pt').to('cuda')
                out = model(**inputs)
                cosine = float((out.image_embeds[0] * out.text_embeds[0]).sum())
                aesthetics = float(aesthetic(out.image_embeds)[0, 0])
            writer.writerow(dict(case_id=ident, arm=arm, clip_cosine=cosine,
                                 aesthetic_score=aesthetics, safety_flag=int(flagged)))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--cases', type=Path, help='Defaults to cases.jsonl under --runs-root.')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--runs-root', type=Path, default=RUNS)
    parser.add_argument('--steps', type=int, default=15)
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--output', type=Path, help='Defaults to generation under --runs-root.')
    parser.add_argument('--seed-offset', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cases = args.cases or args.runs_root / 'cases.jsonl'
    output = args.output or args.runs_root / 'generation'
    rows = [json.loads(line) for line in cases.read_text().splitlines()]
    for row in rows:
        row['generation_seed'] += args.seed_offset
    if not args.score_only:
        render(rows, args.arms, args.steps, output, args.data, args.runs_root)
    for arm in args.arms:
        score(rows, arm, output)


if __name__ == '__main__':
    main()
