"""Render matched Scribble ControlNet outputs for a frozen QuickDraw test manifest."""
import argparse
import fcntl
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import tempfile
import time
import zlib

from PIL import Image
import torch

from generate import MODELS, ROOT, pipeline
from train_llava_repair import write_json

RUN = ROOT / 'runs/llava_test_comparison'
ARMS = ('raw', 'llava', 'vit', 'published', 'published_gan', 'classical', 'clean')
RESOLUTION = 512
STEPS = 15
PNG_END = bytes.fromhex('00000000 49454e44 ae426082')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_manifest(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len(rows) != len({r['case_id'] for r in rows}):
        raise ValueError('Expected one row per distinct case')
    if any(r['split'] != 'test' or r['case_id'] != r['id'] for r in rows):
        raise ValueError('Expected held-out QuickDraw source IDs as case IDs')
    return rows


def starting_noise(seed):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randn((1, 4, 64, 64), generator=generator, dtype=torch.float16)


@lru_cache(maxsize=16384)
def expected_noise_digest(seed):
    return hashlib.sha256(starting_noise(seed).numpy().tobytes()).hexdigest()


def load_condition(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f'Expected a shared 256px condition at {path}')
        return image.convert('RGB').resize((RESOLUTION, RESOLUTION), Image.Resampling.NEAREST)


def prepare_pipeline(prompts):
    pipe = pipeline('scribble')
    for model in (pipe.unet, pipe.controlnet, pipe.vae):
        model.to(memory_format=torch.channels_last)
    labels = sorted(set(prompts))
    embeds, negatives = pipe.encode_prompt(labels, device=torch.device('cuda'),
        num_images_per_prompt=1, do_classifier_free_guidance=True)
    return pipe, {prompt: (embeds[i], negatives[i]) for i, prompt in enumerate(labels)}


def generate(pipe, cache, prompts, images, seeds):
    noise = torch.cat([starting_noise(s) for s in seeds])
    noise_sha = [hashlib.sha256(row.numpy().tobytes()).hexdigest() for row in noise]
    positive = torch.stack([cache[p][0] for p in prompts])
    negative = torch.stack([cache[p][1] for p in prompts])
    result = pipe(prompt_embeds=positive, negative_prompt_embeds=negative, image=images,
                  latents=noise.to('cuda'), num_inference_steps=STEPS, height=RESOLUTION,
                  width=RESOLUTION, guidance_scale=7.5, controlnet_conditioning_scale=1.0)
    if result.nsfw_content_detected is None:
        raise RuntimeError('Expected safety decisions for every generated output')
    return result.images, result.nsfw_content_detected, noise_sha


def settings(row, arm, input_hash, batch_size):
    return dict(case_id=row['case_id'], arm=arm, seed=row['generation_seed'], prompt=row['prompt'],
                steps=STEPS, guidance_scale=7.5, control_scale=1.0, condition_sha256=input_hash,
                resolution=RESOLUTION, input_resolution=256, condition_resize='nearest',
                scheduler='UniPCMultistepScheduler', control='scribble', sd_revision=MODELS['sd15'][1],
                control_revision=MODELS['scribble'][1], batch_size=batch_size,
                precision='float16', memory_format='channels_last', torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), noise='CPU FP16 [4,64,64] seeded per source')


class DamagedCheckpoint(ValueError):
    pass


def validated_record(image, expected, *, strict_settings):
    metadata = image.with_suffix('.json')
    if not metadata.exists():
        if image.exists():
            raise DamagedCheckpoint('Missing metadata')
        return None
    try:
        record = json.loads(metadata.read_bytes())
    except (ValueError, RecursionError) as error:
        raise DamagedCheckpoint('Unreadable JSON') from error
    if not isinstance(record, dict) or not isinstance(record.get('settings'), dict):
        raise DamagedCheckpoint('Missing or malformed settings')
    if record['settings'] != expected:
        if strict_settings:
            raise ValueError(f'Previous render settings differ for {metadata}')
        return None
    if not isinstance(record.get('safety_flag'), bool):
        raise DamagedCheckpoint('Missing or malformed safety decision')
    if record.get('initial_noise_sha256') != expected_noise_digest(expected['seed']):
        raise DamagedCheckpoint('Initial noise digest differs from seeded noise')
    try:
        data = image.read_bytes()
    except FileNotFoundError as error:
        raise DamagedCheckpoint('Missing output PNG') from error
    if hashlib.sha256(data).hexdigest() != record.get('png_sha256'):
        raise DamagedCheckpoint('Output PNG digest mismatch')
    if not data.endswith(PNG_END):
        raise DamagedCheckpoint('Missing or damaged PNG end chunk')
    try:
        with Image.open(io.BytesIO(data), formats=('PNG',)) as saved:
            if saved.size != (RESOLUTION, RESOLUTION) or saved.mode != 'RGB':
                raise ValueError('Unexpected output PNG size or mode')
            saved.verify()
        with Image.open(io.BytesIO(data), formats=('PNG',)) as saved:
            saved.load()
    except (OSError, ValueError, SyntaxError, EOFError, struct.error, zlib.error,
            Image.DecompressionBombError) as error:
        raise DamagedCheckpoint(f'Unreadable output PNG ({error})') from error
    return record


def quarantine(image, reason):
    root = image.parent.parent / '.quarantine' / image.parent.name
    root.mkdir(parents=True, exist_ok=True)
    incident = Path(tempfile.mkdtemp(dir=root, prefix=image.stem + '-'))
    for path in (image.with_suffix('.json'), image):
        if path.exists():
            path.rename(incident / path.name)
    write_json(incident / 'reason.json', {'reason': str(reason)})
    print(f'Quarantined {image.name} from {image.parent.name} in {incident} ({reason})', flush=True)


def pending_rows(rows, arm, run, batch_size):
    pending = []
    target = run / 'generation' / arm
    target.mkdir(parents=True, exist_ok=True)
    for row in rows:
        ident = row['case_id']
        condition = run / 'conditions' / arm / (ident + '.png')
        image = target / (ident + '.png')
        expected = settings(row, arm, digest(condition), batch_size)
        try:
            if validated_record(image, expected, strict_settings=True) is not None:
                continue
        except DamagedCheckpoint as error:
            quarantine(image, error)
        pending.append((row, condition, expected, image))
    return pending


def reuse_identical_condition(expected, output):
    # Copy only a verified output for the very same input PNG, source, prompt,
    # starting noise, model, batch width, scheduler, scales and precision.
    for other in ARMS:
        if other == expected['arm']:
            continue
        source = output.parent.parent / other / output.name
        try:
            original = validated_record(source, dict(expected, arm=other), strict_settings=False)
        except DamagedCheckpoint:
            # The source arm quarantines its own corrupt files when resumed.
            continue
        if original is None:
            continue
        temporary = output.with_suffix('.partial.png')
        shutil.copyfile(source, temporary)
        temporary.replace(output)
        write_json(output.with_suffix('.json'), dict(settings=expected, safety_flag=original['safety_flag'],
                   png_sha256=original['png_sha256'], initial_noise_sha256=original['initial_noise_sha256'],
                   batch_inference_seconds=0., reused_from=other))
        return True
    return False


@torch.inference_mode()
def render(args):
    rows = read_manifest(args.manifest)
    run = args.run
    out = run / 'generation'
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.render.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(status='running', manifest=args.manifest.name, manifest_sha256=digest(args.manifest),
                     cases=len(rows), arms=list(args.arms), completed={}, started_unix=time.time())
        progress = out / (args.manifest.stem + '_progress.json')
        write_json(progress, state)
        pipe = cache = None
        for arm in args.arms:
            remaining = pending_rows(rows, arm, run, args.batch_size)
            pending = [entry for entry in remaining if not reuse_identical_condition(entry[2], entry[3])]
            state['completed'][arm] = len(rows) - len(pending)
            state['updated_unix'] = time.time()
            write_json(progress, state)
            print(f'{arm}: {len(rows) - len(remaining)} existing, {len(remaining) - len(pending)} exact '
                  f'condition matches, {len(pending)} to render', flush=True)
            if not pending:
                continue
            if pipe is None:
                pipe, cache = prepare_pipeline([r['prompt'] for r in rows])
            for i in range(0, len(pending), args.batch_size):
                batch = pending[i:i + args.batch_size]
                # Fixed batch width in every arm, including resumed runs and the tail.
                padded = batch + [batch[-1]] * (args.batch_size - len(batch))
                images = [load_condition(path) for _, path, _, _ in padded]
                prompts = [r['prompt'] for r, *_ in padded]
                seeds = [r['generation_seed'] for r, *_ in padded]
                start = time.monotonic()
                rendered, flagged, noise_sha = generate(pipe, cache, prompts, images, seeds)
                duration = time.monotonic() - start
                for j, (_, _, expected, output) in enumerate(batch):
                    temporary = output.with_suffix('.partial.png')
                    rendered[j].save(temporary)
                    temporary.replace(output)
                    write_json(output.with_suffix('.json'), dict(settings=expected, safety_flag=bool(flagged[j]),
                               png_sha256=digest(output), initial_noise_sha256=noise_sha[j],
                               batch_inference_seconds=duration))
                done = min(i + len(batch), len(pending))
                if i == 0 or done == len(pending) or i // args.batch_size % 5 == 0:
                    state['completed'][arm] = len(rows)-len(pending)+done
                    state['updated_unix'] = time.time()
                    write_json(progress, state)
                    print(f'{arm}: {len(rows)-len(pending)+done}/{len(rows)}; '
                          f'{duration:.2f}s for batch {args.batch_size}', flush=True)
        state['status'] = 'complete'
        state['updated_unix'] = time.time()
        write_json(progress, state)


@torch.inference_mode()
def benchmark(args):
    # Restrict throughput tuning to an existing held-out validation drawing.
    folder = ROOT / 'runs/llava_repair_80_10_10/example'
    source = json.loads((folder / 'source.json').read_text())
    assert source['split'] == 'val'
    # The prepared example is dark ink on white; restore the ControlNet convention.
    from PIL import ImageOps
    image = ImageOps.invert(load_condition(folder / 'damaged.png'))
    prompt = source['prompt']
    pipe, cache = prepare_pipeline([prompt])
    scores = []
    for width in [1, *args.benchmark_batches]:
        seeds = list(range(342, 342 + width))
        torch.cuda.synchronize()
        start = time.monotonic()
        generate(pipe, cache, [prompt] * width, [image] * width, seeds)
        torch.cuda.synchronize()
        duration = time.monotonic() - start
        row = dict(batch=width, seconds=duration, seconds_per_image=duration / width)
        print(json.dumps(row), flush=True)
        scores.append(row)
    args.run.mkdir(exist_ok=True, parents=True)
    write_json(args.run / 'generation_benchmark.json', dict(validation_source=source['id'],
               gpu=torch.cuda.get_device_name(), warmup=scores[0], measurements=scores[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=ARMS)
    parser.add_argument('--benchmark-batches', type=int, nargs='+')
    args = parser.parse_args()
    if args.batch_size < 1 or any(w < 1 for w in args.benchmark_batches or []):
        parser.error('Choose positive batch sizes')
    torch.set_num_threads(2)
    if args.benchmark_batches:
        benchmark(args)
    else:
        args.manifest = args.manifest or args.run / 'panel.jsonl'
        render(args)


if __name__ == '__main__':
    main()
