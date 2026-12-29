"""Evaluate the full-cohort ViT alongside the archived held-out ControlNet runs."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import lpips
import numpy as np
from PIL import Image
import torch

import generate_llava_test as rendering
import score_test_generations as scoring
from repair import PromptRepair, pass_model
from report_full_test import NAMES as BASELINE_NAMES, table
from test_sketch_repairs import FRACTIONS, MEANS, measure, write_condition, write_csv
from train_llava_repair import ROOT, file_sha256, write_json

NEW = 'vit_matched'
BASE = ROOT/'runs/llava_test_comparison'
OUT = ROOT/'runs/vit_matched_test'
METRICS_DIR = 'generation_metrics_test_cases'
ORIGINAL = scoring.ARMS
ALL = (*ORIGINAL, NEW)


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def ensure(test, message):
    if not test:
        raise ValueError(message)


def manifest(base):
    path = base/'test_cases.jsonl'
    cohort = read_json(base/'test_cohort.json')
    cases = rendering.read_manifest(path)
    ensure(file_sha256(path) == cohort['test_cases_sha256'] and
           len(cases) == cohort['test_sources'] == 10400, 'Incorrect full test manifest')
    return cases, cohort


def transfer(args, cases, cohort):
    """Build a small sidecar index, attested against the archived scoring digest."""
    base, out = args.baseline, args.out
    metrics = base/METRICS_DIR
    protocol = read_json(metrics/'protocol.json')
    ensure(protocol['case_manifest_sha256'] == cohort['test_cases_sha256'] and
           protocol['arms'] == list(ORIGINAL), 'Unexpected archived baseline scoring protocol')
    digest = hashlib.sha256()
    index, common = {}, None
    for case in cases:
        key = case['case_id']
        hashes = {}
        for arm in ORIGINAL:
            record = read_json(base/'generation'/arm/(key+'.json'))
            s = record['settings']
            noise, png, flagged = record['initial_noise_sha256'], record['png_sha256'], record['safety_flag']
            digest.update(json.dumps([s, png, noise, flagged], sort_keys=True).encode() + b'\n')
            signature = {k:s[k] for k in scoring.COMMON}
            if common is None:
                common = signature
            ensure(signature == common and (s['case_id'], s['arm'], s['seed'], s['prompt']) ==
                   (key, arm, case['generation_seed'], case['prompt']), f'Baseline mismatch for {key}/{arm}')
            ensure(hashes.setdefault(s['condition_sha256'], png) == png, 'Conflicting identical conditions')
            if arm == 'raw':
                raw_hash = s['condition_sha256']
            if arm == 'clean':
                clean_hash, clean_png = s['condition_sha256'], png
        index[key] = dict(raw=raw_hash, clean=clean_hash, clean_png=clean_png, noise=noise,
                          condition_outputs=hashes)
    ensure(digest.hexdigest() == protocol['validated_renders_sha256'], 'Archived render metadata changed')
    ensure(file_sha256(metrics/'per_source.csv') == protocol['results_sha256']['per_source.csv'],
           'Archived per-source metrics changed')
    cache = metrics/'checkpoints'/protocol['checkpoint_key']
    metadata = dict(manifest=cohort['test_cases_sha256'], common=common, indices=index,
                    sketch_csv_sha256=file_sha256(base/'sketch_per_source.csv'),
                    protocol_sha256=file_sha256(metrics/'protocol.json'))
    archived = out/'baseline_index.json'
    write_json(archived, metadata)
    files = [archived, base/'test_cases.jsonl', base/'test_cohort.json', base/'sketch_per_source.csv',
             metrics/'protocol.json', metrics/'per_source.csv', cache/'settings.json',
             ROOT/'runs/weights/laion_aesthetic_b32.pth',
             ROOT/'runs/photo_metrics/lpips_cache/hub/checkpoints/alexnet-owt-7be5be79.pth']
    for key in index:
        for arm in ('raw','clean'):
            files.append(base/'conditions'/arm/(key+'.png'))
        for suffix in ('.png','.json'):
            files.append(base/'generation/clean'/(key+suffix))
    for folder in [cache/'features', *(ROOT/'runs/weights'/v for v in ('sd15','scribble','clip32','clean_fid'))]:
        files.extend(p for p in folder.rglob('*') if p.is_file())
    names = sorted(str(p.relative_to(ROOT)) for p in files)
    (out/'transfer_files.txt').write_text('\n'.join(names)+'\n')
    print(f'{len(names):,} files, {sum(p.stat().st_size for p in files)/2**30:.2f} GiB: {out/"transfer_files.txt"}')


def read_gray(path, digest):
    ensure(file_sha256(path) == digest, f'Incorrect input checksum for {path}')
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    ensure(array is not None and array.shape == (256,256) and array.dtype == np.uint8, f'Invalid sketch {path}')
    return array


def sketch(args, cases, cohort, archive):
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    recipe = checkpoint['recipe']
    ensure(recipe['db_sha256'] == cohort['db_sha256'] and recipe['seed'] == cohort['seed'] and
           recipe['size'] == cohort['size'] and recipe['train_sources'] == 83200 and
           recipe['validation_sources'] == 10400, 'ViT checkpoint did not use the matched split and grid')
    device = torch.device(args.device)
    out = args.out
    chunks = out/'sketch_chunks'
    conditions = out/'conditions'/NEW
    chunks.mkdir(exist_ok=True)
    conditions.mkdir(exist_ok=True, parents=True)
    weights = ROOT/'runs/photo_metrics/lpips_cache/hub/checkpoints/alexnet-owt-7be5be79.pth'
    ensure(file_sha256(weights) == scoring.ALEX_HASH, 'Unexpected LPIPS-Alex weights')
    spec = dict(manifest=cohort['test_cases_sha256'], checkpoint=file_sha256(args.checkpoint),
                threshold=checkpoint['threshold'], epoch=checkpoint['epoch'], sketch_size=256,
                sketch_source=hashlib.sha256((inspect.getsource(sketch)+inspect.getsource(read_gray)).encode()).hexdigest(),
                metric_source=file_sha256(ROOT/'experiment/test_sketch_repairs.py'),
                model_source=file_sha256(ROOT/'experiment/repair.py'), batch=args.batch, device=args.device,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None)
    proto = chunks/'protocol.json'
    ensure(not proto.exists() or read_json(proto) == spec, 'Sketch run belongs to a different checkpoint or recipe')
    write_json(proto, spec)
    model = PromptRepair().to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint['model'])
    bank = {p:i for i,p in enumerate(checkpoint['prompts'])}
    features, masks = checkpoint['text_features'].to(device), checkpoint['text_masks'].to(device)
    torch.hub.set_dir(str(weights.parent.parent))
    perceptual = lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval()
    all_rows = []
    for start in range(0,len(cases),100):
        part = cases[start:start+100]
        path = chunks/f'{start:05d}.csv'
        rows = read_csv(path) if scoring.checkpoint_valid(path) else []
        if not (len(rows) == len(part) and all(
            r['case_id'] == c['case_id'] and (conditions/(r['case_id']+'.png')).exists() and
            file_sha256(conditions/(r['case_id']+'.png')) == r['condition_sha256']
            for r,c in zip(rows,part))):
            rows = []
            for j in range(0,len(part),args.batch):
                batch = part[j:j+args.batch]
                arrays = {}
                for arm in ('raw','clean'):
                    arrays[arm] = torch.from_numpy(np.stack([
                        read_gray(args.baseline/'conditions'/arm/(c['case_id']+'.png'),
                                  archive['indices'][c['case_id']][arm]) for c in batch])[:,None]).to(device)
                x = arrays['raw'].to(dtype=torch.float32, memory_format=torch.channels_last)/255.
                ids = [bank[c['prompt']] for c in batch]
                logits = pass_model(model, x, features[ids], masks[ids], device)
                ink = (logits.sigmoid() >= checkpoint['threshold']).byte()*255
                measures = measure(ink, arrays['raw'].bool(), arrays['clean'].bool(), perceptual)
                for c, values, im in zip(batch, measures, ink[:,0].cpu().numpy(), strict=True):
                    ensure(np.isfinite(list(values.values())).all(), f'Nonfinite metrics for {c["case_id"]}')
                    png = conditions/(c['case_id']+'.png')
                    write_condition(png, im)
                    rows.append({k:c[k] for k in ('case_id','category','corruption','severity')} |
                                dict(arm=NEW, **values, condition_sha256=file_sha256(png)))
            write_csv(path,rows)
            scoring.commit_checkpoint(path)
        all_rows.extend(rows)
        write_json(out/'sketch_progress.json', dict(completed=len(all_rows), scheduled=len(cases)))
    ensure(file_sha256(args.baseline/'sketch_per_source.csv') == archive['sketch_csv_sha256'],
           'Archived sketch scores changed')
    merged = read_csv(args.baseline/'sketch_per_source.csv')
    expected_ids = {c['case_id'] for c in cases}
    for arm in ORIGINAL:
        if arm != 'clean':
            ids = [r['case_id'] for r in merged if r['arm'] == arm]
            ensure(len(ids) == len(cases) and set(ids) == expected_ids, f'Incomplete archived sketch scores for {arm}')
    merged.extend([{k:v for k,v in r.items() if k!='condition_sha256'} for r in all_rows])
    write_csv(out/'sketch_per_source.csv',merged)
    groups = defaultdict(list)
    for r in merged:
        groups['all',r['arm']].append(r)
        groups[r['corruption'],r['arm']].append(r)
        groups[f"{r['corruption']}_{r['severity']}",r['arm']].append(r)
    summary = []
    for (kind,arm),rows in groups.items():
        means = {k:float(np.mean([float(r[k]) for r in rows])) for k in MEANS}
        rates = {}
        for key,(a,b) in FRACTIONS.items():
            den = sum(float(r[b]) for r in rows)
            rates[key] = sum(float(r[a]) for r in rows)/den if den else ''
        summary.append(dict(group=kind, arm=arm, sources=len(rows), **means, **rates))
    write_csv(out/'sketch_summary.csv',summary)
    write_intervals(out/'sketch_paired.csv',merged,cases,MEANS,'arm',('llava','raw','vit'))


def write_intervals(path, rows, cases, metrics, method_field, comparators):
    by_key = {(r[method_field],r['case_id']):r for r in rows}
    intervals = []
    for arm in comparators:
        for m in metrics:
            delta = np.array([float(by_key[NEW,c['case_id']][m])-float(by_key[arm,c['case_id']][m])
                              for c in cases])
            lo,hi = scoring.paired_interval(delta,342,2000)
            intervals.append(dict(comparison=NEW+'_minus_'+arm, metric=m, difference=delta.mean(),
                                  low95=lo, high95=hi, sources=len(delta)))
    write_csv(path,intervals)


def reference_links(args):
    for folder in ('generation','conditions'):
        dest = args.out/folder/'clean'
        source = args.baseline/folder/'clean'
        ensure(source.is_dir(), f'Missing archived reference {source}')
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists():
            dest.symlink_to(os.path.relpath(source,dest.parent),target_is_directory=True)
        ensure(dest.resolve() == source.resolve(), f'Unexpected reference path {dest}')


def calibrate_generator(args, cases, archive):
    # Choose these anchors from known eligible inputs before seeing ViT scores.
    excluded = {r['case_id'] for r in read_json(args.baseline/METRICS_DIR/'protocol.json')['excluded']}
    eligible = [c for c in cases if c['case_id'] not in excluded]
    anchors = [next(c for c in eligible if c['corruption'] == kind) for kind in ('identity','erase','extra')]
    pipe, prompt_cache = rendering.prepare_pipeline([c['prompt'] for c in cases])
    results = []
    for c in anchors:
        key = c['case_id']
        archived = archive['indices'][key]
        png = args.baseline/'generation/clean'/(key+'.png')
        condition = args.baseline/'conditions/clean'/png.name
        ensure(file_sha256(png) == archived['clean_png'] and file_sha256(condition) == archived['clean'],
               f'Archive calibration input changed for {key}')
        image, flags, noise = rendering.generate(pipe, prompt_cache, [c['prompt']],
                                                  [rendering.load_condition(condition)], [c['generation_seed']])
        with Image.open(png) as source:
            original = np.asarray(source.convert('RGB'))
        generated = np.asarray(image[0].convert('RGB'))
        delta = np.abs(original.astype(np.int16)-generated)
        results.append(dict(case_id=key, prompt=c['prompt'], seed=c['generation_seed'],
                            baseline_rgb_sha256=hashlib.sha256(original.tobytes()).hexdigest(),
                            current_rgb_sha256=hashlib.sha256(generated.tobytes()).hexdigest(),
                            baseline_safety_flag=False, current_safety_flag=bool(flags[0]),
                            baseline_noise_sha256=archived['noise'], current_noise_sha256=noise[0],
                            pixels_changed=int(np.any(delta,axis=2).sum()), max_channel_difference=int(delta.max())))
    ok = all(r['pixels_changed']==0 and r['current_safety_flag']==r['baseline_safety_flag']
             and r['current_noise_sha256']==r['baseline_noise_sha256'] for r in results)
    path = args.out/'generation_calibration.json'
    write_json(path,dict(passed=ok,anchors=results,torch=str(torch.__version__),cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(),expected_settings=archive['common']))
    ensure(ok, f'The new node produced different reference pixels, flags or noise. See {path} before scoring.')
    print(f'Cross-node generation calibration passed on {len(anchors)} clean references.',flush=True)


def render(args, cases, archive):
    reference_links(args)
    torch.set_num_threads(2)
    trained = read_json(args.out/'sketch_chunks/protocol.json')
    ensure(trained['checkpoint'] == file_sha256(args.checkpoint) and
           read_json(args.out/'sketch_progress.json')['completed'] == len(cases), 'Incomplete matched ViT conditions')
    s = rendering.settings(cases[0], NEW, '', 1)
    ensure(all(s[k] == v for k,v in archive['common'].items()), 'Render configuration differs from baseline')
    calibrate_generator(args,cases,archive)
    rendering.render(SimpleNamespace(manifest=args.baseline/'test_cases.jsonl', run=args.out,
                                    batch_size=1, arms=(NEW,)))


@contextmanager
def scoring_methods(arms):
    # The archived scorer takes its method set from module configuration. Limit each
    # pass to the methods whose features or pair scores it needs, and restore afterwards.
    previous = scoring.ARMS
    scoring.ARMS = tuple(arms)
    try:
        yield
    finally:
        scoring.ARMS = previous


def reindex_features(old,cache,old_cases,keep,settings):
    step = settings['batch_size'] * settings['batches_per_chunk']
    for arm in ORIGINAL:
        chunks = []
        for i in range(0,len(old_cases),step):
            path = old/'features'/arm/f'{i:06d}.npy'
            ensure(scoring.checkpoint_valid(path), f'Damaged archived features at {path}')
            array = np.load(path,allow_pickle=False)
            ensure(array.shape == (min(step,len(old_cases)-i),2048), f'Wrong feature shape for {path}')
            chunks.append(array[keep[i:i+step]])
        values = np.concatenate(chunks)
        folder = cache/'features'/arm
        folder.mkdir(parents=True,exist_ok=True)
        for i in range(0,len(values),step):
            path = folder/f'{i:06d}.npy'
            if not scoring.checkpoint_valid(path):
                tmp = path.with_suffix('.npy.partial')
                with tmp.open('wb') as f:
                    np.save(f,values[i:i+step],allow_pickle=False)
                tmp.replace(path)
                scoring.commit_checkpoint(path)


def report(args, cases, selected, summary, sketch_recipe):
    names = dict(BASELINE_NAMES, vit='Pilot ViT (1,200 training drawings)',
                 vit_matched='Matched ViT (83,200 training drawings)')
    sketch_rows = {r['arm']:r for r in read_csv(args.out/'sketch_summary.csv') if r['group']=='all'}
    image_rows = []
    for row in summary:
        arm = row['method']
        fidelity = row['lpips_to_clean_render']
        fid, kid = row['fid_to_clean_renders'], row['kid_to_disjoint_clean_renders']
        image_rows.append([names[arm], f'{fidelity:.4f}', f'{fid:.2f}', f'{kid:.6f}',
                           f"{row['image_cosine_to_clean_render']:.4f}", f"{row['generated_contour_f1']:.4f}"])
    sketch_table = [[names[arm], *[f'{float(sketch_rows[arm][m]):.4f}'
                     for m in ('stroke_f1','stroke_f1_tol2','lpips','missing_ink_recall','added_ink_removal')]]
                    for arm in ALL if arm in sketch_rows]
    pair_table = []
    for source, filename in [('Sketch',args.out/'sketch_paired.csv'),('Render',args.out/'image_metrics/paired.csv')]:
        for row in read_csv(filename):
            if row['comparison'] != NEW+'_minus_llava':
                continue
            pair_table.append([source,row['metric'],f"{float(row['difference']):+.4f}",
                               f"{float(row['low95']):+.4f} to {float(row['high95']):+.4f}"])
    lines = ['# Matched full-cohort ViT and LLaVA sketch repair',
             f'Both models trained on the same 83,200 QuickDraw sources and used the same 10,400 validation '
             f'drawings to choose their checkpoint and threshold. The selected ViT checkpoint was epoch '
             f"{sketch_recipe['epoch']} at threshold {sketch_recipe['threshold']:.2f}. The original pilot is "
             'listed separately. The two full-cohort systems use different pretrained components and architectures.',
             f'All {len(cases):,} held-out sources received a ViT repair and ControlNet render. The image '
             f'metrics use {len(selected):,} sources after the union of safety flags across eight settings '
             f'excluded {len(cases)-len(selected):,}. Each source shares its prompt and initial noise across methods. '
             'The reference is the ControlNet render from the intact sketch. FID and KID were recomputed '
             'on this same intersection for every arm.',
             '## Generated images',
             table(['Condition','LPIPS ↓','FID ↓','KID ↓','Image CLIP ↑','Contour F1 ↑'], image_rows),
             '## Sketch recovery on all 10,400 drawings',
             table(['Condition','Stroke F1 ↑','F1 within 2 px ↑','Sketch LPIPS ↓','Missing ink recovered ↑',
                    'Extra ink removed ↑'],sketch_table),
             '## Paired differences between the matched models',
             'Differences use matched ViT minus LLaVA. The intervals use 2,000 paired bootstrap resamples.',
             table(['Measurement','Metric','Difference','95% interval'],pair_table),
             '[Image scores](image_metrics/summary.csv) · [Sketch scores by damage](sketch_summary.csv) · '
             '[Each generated image](image_metrics/per_source.csv) · [Safety exclusions](image_metrics/protocol.json)']
    path = args.out/'REPORT.md'
    tmp = path.with_suffix('.md.partial')
    tmp.write_text('\n\n'.join(lines)+'\n')
    tmp.replace(path)


def score(args,cases,cohort,archive):
    reference_links(args)
    torch.set_num_threads(4)
    calibration = args.out/'generation_calibration.json'
    ensure(read_json(calibration)['passed'], 'Generation calibration did not pass')
    base_metrics = args.baseline/METRICS_DIR
    proto_path = base_metrics/'protocol.json'
    ensure(file_sha256(proto_path) == archive['protocol_sha256'], 'Archived scoring protocol changed')
    old = read_json(proto_path)
    sketch_recipe = read_json(args.out/'sketch_chunks/protocol.json')
    ensure(sketch_recipe['checkpoint'] == file_sha256(args.checkpoint) and
           sketch_recipe['manifest'] == cohort['test_cases_sha256'], 'Checkpoint and test sketch protocol differ')
    orig_cache = base_metrics/'checkpoints'/old['checkpoint_key']
    old_settings = read_json(orig_cache/'settings.json')
    ensure(hashlib.sha256(json.dumps(old_settings,sort_keys=True).encode()).hexdigest() == old['checkpoint_key'],
           'Invalid archived cache identity')
    previous_flags = {r['case_id']:r['flagged_methods'] for r in old['excluded']}
    exclusions, digest = {}, hashlib.sha256()
    for case in cases:
        key = case['case_id']
        source = archive['indices'][key]
        image = args.out/'generation'/NEW/(key+'.png')
        input_hash = file_sha256(args.out/'conditions'/NEW/image.name)
        r = read_json(image.with_suffix('.json'))
        spec = dict(case_id=key, arm=NEW, seed=case['generation_seed'], prompt=case['prompt'],
                    condition_sha256=input_hash, **archive['common'])
        ensure(r['settings']==spec and isinstance(r['safety_flag'],bool) and
               r['initial_noise_sha256']==source['noise']==rendering.expected_noise_digest(case['generation_seed'])
               and file_sha256(image)==r['png_sha256'], f'Unmatched render or settings for {key}')
        expectation = source['condition_outputs'].get(input_hash)
        ensure(expectation is None or expectation == r['png_sha256'], f'Identical condition rendered differently for {key}')
        ensure(file_sha256(args.out/'generation/clean'/image.name)==source['clean_png'] and
               file_sha256(args.out/'conditions/clean'/image.name)==source['clean'], f'Archived reference changed for {key}')
        flags = [*previous_flags.get(key,[]), *([NEW] if r['safety_flag'] else [])]
        if flags:
            exclusions[key] = flags
        digest.update(json.dumps([key,r['png_sha256'],spec,r['safety_flag']],sort_keys=True).encode())
    old_cases = [c for c in cases if c['case_id'] not in previous_flags]
    keep = np.array([c['case_id'] not in exclusions for c in old_cases])
    selected = [c for c in cases if c['case_id'] not in exclusions]
    ensure(len(old_cases) == old['matched_sources'] and len(selected)>4, 'Unexpected matched sample count')
    out = args.out/'image_metrics'
    out.mkdir(exist_ok=True)
    single = out/'new_arm'
    single.mkdir(exist_ok=True)
    options = SimpleNamespace(run=args.out, cases=args.baseline/'test_cases.jsonl', out=single, device=args.device,
                              batch_size=old_settings['batch_size'], batches_per_chunk=old_settings['batches_per_chunk'])
    digest.update(archive['protocol_sha256'].encode())
    digest.update(file_sha256(Path(__file__)).encode())
    cache = scoring.checkpoint_namespace(options,digest.hexdigest())
    new_settings = read_json(cache/'settings.json')
    ensure(all(new_settings[k] == old_settings[k] for k in ('files','packages','open_cv','device','gpu')),
           'Metric model, software, or device configuration differs from the archived scoring environment')
    with scoring_methods((NEW,)):
        current = scoring.score_pairs(selected,options,cache)
    reindex_features(orig_cache,cache,old_cases,keep,old_settings)
    with scoring_methods(ALL):
        distribution = scoring.distribution(selected,options,cache)
    ensure(file_sha256(base_metrics/'per_source.csv')==old['results_sha256']['per_source.csv'],
           'Archived per-source scores changed')
    rows = [r for r in read_csv(base_metrics/'per_source.csv') if r['case_id'] not in exclusions]+current
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r['method']].append(r)
    keys = [c['case_id'] for c in selected]
    summary = []
    for arm in ALL:
        group = by_arm[arm]
        ensure([r['case_id'] for r in group]==keys, f'Unmatched source sequence for {arm}')
        means = {m:float(np.mean([float(r[m]) for r in group])) for m in scoring.METRICS}
        summary.append(dict(method=arm,sources=len(keys),**means,**distribution[arm]))
    write_csv(out/'per_source.csv',rows)
    write_csv(out/'summary.csv',summary)
    write_intervals(out/'paired.csv',rows,selected,scoring.METRICS,'method',('llava','raw','vit'))
    write_json(out/'protocol.json',dict(scheduled=len(cases), matched=len(selected), original_scored=len(old_cases),
               case_manifest_sha256=cohort['test_cases_sha256'], baseline_protocol_sha256=archive['protocol_sha256'],
               arms=ALL, flags=exclusions, flag_counts=dict(Counter(a for flags in exclusions.values() for a in flags)),
               archive_feature_cache=old['checkpoint_key'], cache=cache.name, sketch_checkpoint=sketch_recipe['checkpoint'],
               validation_epoch=sketch_recipe['epoch'], validation_threshold=sketch_recipe['threshold'],
               calibration_sha256=file_sha256(calibration),
               results_sha256={f:file_sha256(out/f) for f in ('per_source.csv','summary.csv','paired.csv')}))
    report(args,cases,selected,summary,sketch_recipe)
    print(f'Compared all eight conditions on {len(selected)} jointly eligible draws of {len(cases)}',flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('transfer','sketch','render','score','all'))
    parser.add_argument('--baseline',type=Path,default=BASE)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'runs/vit_repair_80_10_10/best.pt')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--batch',type=int,default=8)
    args = parser.parse_args()
    args.baseline, args.out = args.baseline.resolve(), args.out.resolve()
    if args.baseline == args.out or args.out.is_relative_to(args.baseline) or args.batch < 1:
        parser.error('Use a separate output directory and a positive batch size')
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cases,cohort = manifest(args.baseline)
    with (args.out/'.evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action=='transfer':
            transfer(args,cases,cohort)
            return
        archive = read_json(args.out/'baseline_index.json')
        ensure(archive['manifest']==cohort['test_cases_sha256'] and
               set(archive['indices'])=={c['case_id'] for c in cases}, 'Incomplete archived case index')
        for stage in (('sketch','render','score') if args.action=='all' else (args.action,)):
            write_json(args.out/'progress.json',dict(stage=stage,status='running'))
            if stage=='sketch':
                sketch(args,cases,cohort,archive)
            elif stage=='render':
                render(args,cases,archive)
            else:
                score(args,cases,cohort,archive)
        write_json(args.out/'progress.json',dict(stage=stage,status='complete'))


if __name__ == '__main__':
    main()
