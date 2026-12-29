"""Compare frozen ControlNet renders to the same source's intact-condition render."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import lpips
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor
from cleanfid import fid
from cleanfid.inception_torchscript import InceptionV3W

from evaluate import boundary, write_csv
from llava_prompt_validation import paired_interval
from paired_lpips import ALEX_HASH, ROOT
from photo_distribution import empirical_fid, INCEPTION, WEIGHT_HASH
from photo_cases import manifest
from train_llava_repair import file_sha256, write_json


RUN = ROOT / 'runs/llava_test_comparison'
ARMS = ('raw', 'llava', 'vit', 'published', 'published_gan', 'classical', 'clean')
COMMON = ('steps', 'guidance_scale', 'control_scale', 'scheduler', 'control',
          'sd_revision', 'control_revision', 'resolution', 'input_resolution', 'condition_resize',
          'batch_size', 'precision', 'memory_format', 'torch', 'gpu', 'noise')
METRICS = ('lpips_to_clean_render', 'image_cosine_to_clean_render', 'prompt_cosine',
           'generated_contour_f1', 'clean_contour_recall', 'predicted_aesthetics')


def atomic_csv(path, rows):
    temp = path.with_suffix('.csv.partial')
    write_csv(temp, rows)
    temp.replace(path)


def checkpoint_valid(path):
    marker = path.with_suffix(path.suffix + '.sha256')
    return path.is_file() and marker.is_file() and marker.read_bytes().strip() == file_sha256(path).encode()


def commit_checkpoint(path):
    marker = path.with_suffix(path.suffix + '.sha256')
    temp = marker.with_suffix('.sha256.partial')
    temp.write_text(file_sha256(path) + '\n')
    temp.replace(marker)


def checkpoint_namespace(args, render_digest):
    weights = ROOT / 'runs/weights'
    clip = weights / 'clip32'
    files = {f'clip/{p.name}': p for p in clip.iterdir() if p.is_file()}
    files.update({
        'aesthetics': weights / 'laion_aesthetic_b32.pth',
        'inception': weights / 'clean_fid' / INCEPTION,
        'alexnet': ROOT / 'runs/photo_metrics/lpips_cache/hub/checkpoints/alexnet-owt-7be5be79.pth',
        'lpips': Path(lpips.__file__).parent / 'weights/v0.1/alex.pth',
    })
    source_dir = Path(__file__).resolve().parent
    for name in ('score_test_generations.py', 'evaluate.py', 'photo_distribution.py',
                 'llava_prompt_validation.py'):
        files[name] = source_dir / name
    hashes = {k: file_sha256(v) for k, v in files.items()}
    if hashes['inception'] != WEIGHT_HASH or hashes['alexnet'] != ALEX_HASH:
        raise ValueError('Unexpected scoring backbone weights')
    spec = dict(case_manifest_sha256=file_sha256(args.cases), renders_sha256=render_digest,
                files=hashes, open_cv=cv2.__version__,
                packages={p: version(p) for p in ('clean-fid', 'torch', 'torchvision', 'transformers',
                                                  'lpips', 'numpy', 'scipy', 'Pillow')},
                device=args.device, gpu=torch.cuda.get_device_name() if args.device == 'cuda' else None,
                batch_size=args.batch_size, batches_per_chunk=args.batches_per_chunk)
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    folder = args.out / 'checkpoints' / key
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'settings.json', spec)
    return folder


def report_progress(out, stage, **fields):
    state = dict(stage=stage, **fields)
    write_json(out / 'scoring_progress.json', state)
    print(json.dumps(state), flush=True)


def paired_cases(run, cases, digest=None):
    accepted, excluded = [], []
    seen, seen_cases = set(), set()
    for row in cases:
        key = row['case_id']
        if row['split'] != 'test' or row['id'] in seen or key in seen_cases:
            raise ValueError(f'Expected unique test sources, got {key}')
        seen.add(row['id'])
        seen_cases.add(key)
        flags, common = [], []
        identical_conditions = {}
        for arm in ARMS:
            image = run/'generation'/arm/f'{key}.png'
            record = json.loads(image.with_suffix('.json').read_text())
            spec = record['settings']
            if (spec['case_id'], spec['arm'], spec['seed'], spec['prompt']) != (
                    key, arm, row['generation_seed'], row['prompt']):
                raise ValueError(f'Case settings mismatch for {image}')
            if record['png_sha256'] != file_sha256(image):
                raise ValueError(f'Unexpected image digest for {image}')
            if spec['condition_sha256'] != file_sha256(run/'conditions'/arm/image.name):
                raise ValueError(f'Condition digest mismatch for {image}')
            other = identical_conditions.setdefault(spec['condition_sha256'], record['png_sha256'])
            if other != record['png_sha256']:
                raise ValueError(f'Identical conditions produced different PNGs for {key}')
            common.append((record['initial_noise_sha256'], *(spec[k] for k in COMMON)))
            if not isinstance(record['safety_flag'], bool):
                raise ValueError(f'Missing safety status for {image}')
            if digest is not None:
                digest.update(json.dumps([spec, record['png_sha256'], record['initial_noise_sha256'],
                                          record['safety_flag']], sort_keys=True).encode() + b'\n')
            if record['safety_flag']:
                flags.append(arm)
        if len(set(common)) != 1:
            raise ValueError(f'Unmatched diffusion settings for {key}')
        if flags:
            excluded.append(dict(case_id=key, flagged_methods=flags))
        else:
            accepted.append(row)
    return accepted, excluded


def rgb_batch(paths):
    rgb = []
    for path in paths:
        with Image.open(path) as im:
            if im.size != (512, 512):
                raise ValueError(f'Unexpected render size for {path}')
            rgb.append(im.convert('RGB'))
    return rgb


def perceptual_input(images, device):
    array = np.stack([np.asarray(image) for image in images])
    return torch.from_numpy(array).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.)


def pair_models(cases, device):
    weights = ROOT/'runs/weights'
    clip = CLIPModel.from_pretrained(weights/'clip32', local_files_only=True).to(device).eval()
    aesthetic = torch.nn.Linear(clip.config.projection_dim, 1)
    aesthetic.load_state_dict(torch.load(weights/'laion_aesthetic_b32.pth', weights_only=True))
    aesthetic = aesthetic.to(device).eval()
    processor = CLIPProcessor.from_pretrained(weights/'clip32', local_files_only=True, use_fast=False)
    prompts = sorted({c['prompt'] for c in cases})
    text_inputs = processor(text=prompts, padding=True, return_tensors='pt').to(device)
    text_features = normalize(clip.get_text_features(**text_inputs), dim=-1)
    text_index = {text: i for i, text in enumerate(prompts)}
    torch.hub.set_dir(str(ROOT/'runs/photo_metrics/lpips_cache/hub'))
    perceptual = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval()
    return clip, aesthetic, processor, text_features, text_index, perceptual


def pair_chunk(cases, run, device, batch_size, models):
    clip, aesthetic, processor, text_features, text_index, perceptual = models
    rows = []
    for offset in range(0, len(cases), batch_size):
        current = cases[offset:offset+batch_size]
        names = [c['case_id'] + '.png' for c in current]
        text = text_features[[text_index[c['prompt']] for c in current]]
        clean = rgb_batch([run/'generation/clean'/name for name in names])
        clean_tensor = perceptual_input(clean, device)
        clean_feat = normalize(clip.get_image_features(
            **processor(images=clean, return_tensors='pt').to(device)), dim=-1)
        contours = []
        for name in names:
            with Image.open(run/'conditions/clean'/name) as im:
                contours.append(np.asarray(im.convert('L').resize((512, 512), Image.Resampling.NEAREST)) >= 128)
        for arm in ARMS:
            if arm == 'clean':
                images, features = clean, clean_feat
                distance = [0.] * len(current)
            else:
                images = rgb_batch([run/'generation'/arm/name for name in names])
                features = normalize(clip.get_image_features(
                    **processor(images=images, return_tensors='pt').to(device)), dim=-1)
                distance = perceptual(clean_tensor, perceptual_input(images, device)).flatten().tolist()
            img_cos = (features * clean_feat).sum(-1).tolist()
            prompt_cos = (features * text).sum(-1).tolist()
            aesthetic_scores = aesthetic(features).flatten().tolist()
            for j, c in enumerate(current):
                edges = cv2.Canny(np.asarray(images[j].convert('L')), 100, 200).astype(bool)
                bf, recall = boundary(edges, contours[j], radius=3)
                rows.append(dict(case_id=c['case_id'], category=c['category'], corruption=c['corruption'],
                                 severity=c['severity'], method=arm, lpips_to_clean_render=distance[j],
                                 image_cosine_to_clean_render=img_cos[j], prompt_cosine=prompt_cos[j],
                                 generated_contour_f1=bf, clean_contour_recall=recall,
                                 predicted_aesthetics=aesthetic_scores[j]))
    return rows


def score_pairs(cases, args, cache):
    folder = cache / 'pairs'
    folder.mkdir(exist_ok=True)
    chunk_size = args.batch_size * args.batches_per_chunk
    rows, models = [], None
    for start in range(0, len(cases), chunk_size):
        part = cases[start:start + chunk_size]
        path = folder / f'{start:06d}.json'
        if checkpoint_valid(path):
            chunk = json.loads(path.read_text())
        else:
            if models is None:
                models = pair_models(cases, args.device)
            chunk = pair_chunk(part, args.run, args.device, args.batch_size, models)
            write_json(path, chunk)
            commit_checkpoint(path)
        rows.extend(chunk)
        report_progress(args.out, 'paired', completed=start + len(part), total=len(cases))
    atomic_csv(args.out / 'per_source.csv', rows)
    return rows


def two_folds(cases):
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        groups[case['category']].append(i)
    fold = np.zeros(len(cases), dtype=bool)
    for category, indices in sorted(groups.items()):
        ordered = sorted(indices, key=lambda i: hashlib.sha256(
            ('fold342/' + cases[i]['case_id']).encode()).digest())
        fold[ordered[::2]] = True
    return fold


def cubic_gram(left, right):
    kernel = left @ right.T
    kernel /= left.shape[1]
    kernel += 1
    np.power(kernel, 3, out=kernel)
    return kernel


def disjoint_kid(reference, generated):
    m = min(len(reference), len(generated), 1000)
    repeats = 1 if len(reference) == len(generated) == m else 100
    # Reuse the same cubic kernels across the 100 overlapping subsets. Fall back
    # to the package routine for small panels and for folds above the RAM budget.
    if max(len(reference), len(generated)) <= 1000 or max(len(reference), len(generated)) > 8000:
        np.random.seed(342)
        return float(fid.kernel_distance(reference, generated, num_subsets=repeats, max_subset_size=m))
    ref_kernel = cubic_gram(reference, reference)
    gen_kernel = cubic_gram(generated, generated)
    cross_kernel = cubic_gram(generated, reference)
    rng = np.random.RandomState(342)
    total = 0.
    for _ in range(repeats):
        gen = rng.choice(len(generated), m, replace=False)
        ref = rng.choice(len(reference), m, replace=False)
        within = gen_kernel[np.ix_(gen, gen)] + ref_kernel[np.ix_(ref, ref)]
        cross = cross_kernel[np.ix_(gen, ref)]
        total += (within.sum() - within.trace()) / (m - 1) - cross.sum() * 2 / m
    return float(total / repeats / m)


def distribution(cases, args, cache):
    weights = ROOT / 'runs/weights/clean_fid'
    inception = None
    chunk_size = args.batch_size * args.batches_per_chunk

    def features(arm):
        nonlocal inception
        folder = cache / 'features' / arm
        folder.mkdir(parents=True, exist_ok=True)
        values = np.empty((len(cases), 2048), dtype=np.float64)
        for start in range(0, len(cases), chunk_size):
            part = cases[start:start + chunk_size]
            path = folder / f'{start:06d}.npy'
            if checkpoint_valid(path):
                chunk = np.load(path, allow_pickle=False)
            else:
                if inception is None:
                    inception = InceptionV3W(str(weights), download=False).to(args.device).eval()
                paths = [str(args.run / 'generation' / arm / (row['case_id'] + '.png')) for row in part]
                chunk = fid.get_files_features(paths, model=inception, mode='clean', device=args.device,
                                               num_workers=0, batch_size=args.batch_size, verbose=False)
                if chunk.shape != (len(part), 2048) or not np.isfinite(chunk).all():
                    raise ValueError(f'Invalid Inception features for {arm} starting at {start}')
                temp = path.with_suffix('.npy.partial')
                with temp.open('wb') as output:
                    np.save(output, chunk, allow_pickle=False)
                temp.replace(path)
                commit_checkpoint(path)
            values[start:start + len(part)] = chunk
            report_progress(args.out, 'inception', arm=arm, completed=start + len(part), total=len(cases))
        return values

    fold = two_folds(cases)
    if min(fold.sum(), (~fold).sum()) < 2:
        raise ValueError('Not enough joint cases for disjoint-source KID')
    folder = cache / 'distributions'
    folder.mkdir(exist_ok=True)
    reference, reference_stats = None, None
    result = {}
    for arm in ARMS:
        path = folder / (arm + '.json')
        if checkpoint_valid(path):
            result[arm] = json.loads(path.read_text())
            continue
        if reference is None:
            reference = features('clean')
            if len(cases) >= reference.shape[1]:
                reference_stats = (reference.mean(axis=0), np.cov(reference, rowvar=False))
        feat = reference if arm == 'clean' else features(arm)
        report_progress(args.out, 'distribution', arm=arm)
        if arm == 'clean':
            distance = 0.
        elif reference_stats is None:
            distance = empirical_fid(reference, feat)
        else:
            distance = float(fid.frechet_distance(*reference_stats, feat.mean(axis=0), np.cov(feat, rowvar=False)))
        # Each cross term compares source-disjoint folds. Swap their roles and average.
        kid = (disjoint_kid(reference[fold], feat[~fold]) + disjoint_kid(reference[~fold], feat[fold])) / 2
        result[arm] = dict(fid_to_clean_renders=distance, kid_to_disjoint_clean_renders=kid)
        write_json(path, result[arm])
        commit_checkpoint(path)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--cases', type=Path, help='Defaults to panel.jsonl under --run')
    parser.add_argument('--out', type=Path, help='Defaults to generation_metrics_<manifest stem> under --run')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--batches-per-chunk', type=int, default=4,
                        help='Save paired metrics and Inception features every N inference batches')
    args = parser.parse_args()
    args.cases = args.cases or args.run/'panel.jsonl'
    args.out = args.out or args.run/('generation_metrics_' + args.cases.stem)
    if min(args.batch_size, args.batches_per_chunk) < 1:
        parser.error('Batch size and batches per chunk must be positive')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'scoring.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Scoring is already active in {args.out}')
        run_scores(args)


def run_scores(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cases = manifest(args.cases)
    report_progress(args.out, 'validating', scheduled=len(cases))
    render_digest = hashlib.sha256()
    included, excluded = paired_cases(args.run, cases, render_digest)
    cache = checkpoint_namespace(args, render_digest.hexdigest())
    if len(included) < 4:
        raise ValueError('At least four jointly eligible cases are required for the distribution comparison')
    rows = score_pairs(included, args, cache)
    scores = distribution(included, args, cache)
    arrays = {}
    for arm in ARMS:
        group = [r for r in rows if r['method']==arm]
        arrays[arm] = {k: np.array([r[k] for r in group]) for k in METRICS}
    summary = [dict(method=arm, sources=len(included), **{k: float(v.mean()) for k,v in arrays[arm].items()},
                    **scores[arm]) for arm in ARMS]
    intervals = []
    for arm in ARMS:
        if arm in ('clean','llava'):
            continue
        for key in METRICS:
            diff = arrays['llava'][key] - arrays[arm][key]
            low, high = paired_interval(diff, 342, 2000)
            intervals.append(dict(comparison='llava_minus_'+arm, metric=key, difference=float(diff.mean()),
                                  low95=low, high95=high, sources=len(diff)))
    atomic_csv(args.out/'summary.csv', summary)
    atomic_csv(args.out/'paired.csv', intervals)
    write_json(args.out/'protocol.json', dict(case_manifest_sha256=file_sha256(args.cases),
        checkpoint_key=cache.name, validated_renders_sha256=render_digest.hexdigest(),
        results_sha256={p: file_sha256(args.out/p) for p in ('per_source.csv', 'summary.csv', 'paired.csv')},
        scheduled_sources=len(cases), matched_sources=len(included), arms=ARMS,
        excluded=excluded, flag_counts=dict(Counter(a for x in excluded for a in x['flagged_methods'])),
        reference='Frozen ControlNet output using intact sketch, same prompt and generation seed.',
        lpips='LPIPS-Alex v0.1 evaluated at native 512 px using RGB in [-1,1].',
        clip='Normalized CLIP ViT-B/32 image and text embeddings.',
        aesthetics='LAION aesthetic predictor V1 linear head on normalized CLIP ViT-B/32 embeddings.',
        contours='Canny 100/200 on generated luminance against intact sketch upsampled by nearest neighbor; 3px tolerance.',
        fid='Clean-FID 2048D Inception features, matched collection of intact-condition synthetic renders.',
        kid='Unscaled cubic Clean-FID KID, two category-stratified, source-disjoint folds, mean over both directions.',
        uncertainty='2000 paired resamples of original drawings, seed 342.'))
    report_progress(args.out, 'complete', scheduled=len(cases), included=len(included), checkpoint_key=cache.name)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
