"""Train the pilot PromptRepair architecture on the full LLaVA repair protocol."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import time

import torch
from torch import nn

from compact_dataset import EVAL_VARIANTS
from repair import PromptRepair, encode_text, loss_fn, pass_model
from train_llava_repair import (
    ROOT, OneView, THRESHOLDS, TRAIN_VARIANTS, add_metrics, batches, file_sha256,
    init_totals, validation_report, write_checkpoint, write_json,
)


def check_raw(reference, report):
    # An architecture-independent check on the complete collection of damaged
    # and target pixels, in every fixed validation condition.
    for variant, values in reference['raw_by_variant'].items():
        for name, expected in values.items():
            actual = report['raw_by_variant'][variant][name]
            if actual == expected:
                continue
            if actual is None or expected is None or not math.isclose(actual, expected, abs_tol=1e-10):
                raise ValueError(f'Validation data differ from LLaVA for {variant}/{name}')


def train(args):
    torch.set_num_threads(4)
    device = torch.device(args.device)
    reference = json.loads(args.reference.read_text())
    config = reference['recipe']
    history = reference['history']
    epochs = len(history)
    if not epochs or [r['epoch'] for r in history] != list(range(1, epochs + 1)):
        raise ValueError('Reference must be a complete, ordered LLaVA training history')
    if (config['train_variants'] != list(map(list, TRAIN_VARIANTS))
            or config['validation_variants'] != list(map(list, EVAL_VARIANTS))
            or any(set(row['threshold_macro_f1']) != {str(t) for t in THRESHOLDS}
                   for row in history)):
        raise ValueError('Data variants or validation thresholds differ from the reference run')
    if file_sha256(args.db) != config['db_sha256']:
        raise ValueError('Database digest differs from the LLaVA training database')
    size, seed, batch_size = (config[k] for k in ('size', 'seed', 'batch_size'))
    train_data = OneView(args.db, 'train', size, seed)
    val_data = OneView(args.db, 'val', size, seed)
    if (len(train_data), len(val_data)) != (config['train_sources'], config['validation_sources']):
        raise ValueError('Unexpected training or validation source counts')
    prompts = sorted(set(train_data.base.prompts) | set(val_data.base.prompts))
    prompt_index = {p: i for i, p in enumerate(prompts)}
    clip_files = {str(path.relative_to(args.weights)): file_sha256(path)
                  for folder in ('tokenizer', 'text_encoder') for path in (args.weights/folder).iterdir()
                  if path.is_file()}
    source_files = [Path(__file__), ROOT/'experiment/repair.py', ROOT/'experiment/train_llava_repair.py',
                    ROOT/'experiment/compact_dataset.py', ROOT/'experiment/quickdraw_raster.py',
                    ROOT/'scripts/prepare_sketch_data.py']
    torch.manual_seed(seed)
    model = PromptRepair().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
    recipe = dict(
        architecture='PromptRepair', version=1, db_sha256=config['db_sha256'],
        reference_sha256=file_sha256(args.reference), torch=str(torch.__version__),
        code_sha256={p.name: file_sha256(p) for p in source_files}, text_encoder_files=clip_files,
        size=size, seed=seed, batch_size=batch_size, lr=config['lr'], epochs=epochs,
        weight_decay=0.01, gradient_clip_norm=2., prompt_dropout=0., thresholds=list(THRESHOLDS),
        train_sources=len(train_data), validation_sources=len(val_data), train_variants=config['train_variants'],
        validation_variants=config['validation_variants'], precision='bf16 autocast' if device.type=='cuda' else 'fp32',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    latest = args.out/'latest.pt'
    state = dict(epoch=0, phase='train', offset=0, updates=0, loss_sum=0., val_totals=init_totals(),
                 history=[], best=None)
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved['recipe'] != recipe or saved['bank']['prompts'] != prompts:
            raise ValueError('Saved training recipe differs from the reference or current inputs')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        state, bank = saved['state'], saved['bank']
        del saved
    else:
        features, masks = encode_text(prompts, args.weights, device)
        bank = dict(prompts=prompts, text_features=features, text_masks=masks)
    features, masks = bank['text_features'].to(device), bank['text_masks'].to(device)

    def publish_selection():
        if state['best'] is not None:
            write_checkpoint(args.out/'best.pt', dict(**state['best'], **bank, recipe=recipe, without_text=False))
        write_json(args.out/'training.json', dict(recipe=recipe, history=state['history']))

    def save():
        write_checkpoint(latest, dict(recipe=recipe, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                      state=state, bank=bank))
        progress = {key: state[key] for key in ('phase', 'epoch', 'offset', 'updates')}
        progress.update(status='complete' if state['epoch'] == epochs else 'running', updated_unix=time.time(),
                        train_sources=len(train_data), validation_sources=len(val_data))
        write_json(args.out/'progress.json', progress)
        print(json.dumps(progress), flush=True)

    print(json.dumps(dict(event='start', recipe=recipe)), flush=True)
    # If power failed between the durable training snapshot and publication of
    # its selected model, re-publish the winning model from the same snapshot.
    publish_selection()
    save()
    tick = time.monotonic()
    while state['epoch'] < epochs:
        epoch = state['epoch']
        training = state['phase'] == 'train'
        data = train_data if training else val_data
        data.set_epoch(epoch)
        model.train(training)
        order = (torch.randperm(len(data), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
                 if training else range(len(data)))
        loader = batches(data, order[state['offset']:], batch_size, args.workers, device)
        for raw, target, captions, variant in loader:
            x = raw.to(device, dtype=torch.float32, non_blocking=True, memory_format=torch.channels_last).div_(255)
            y = target.to(device, dtype=torch.float32, non_blocking=True, memory_format=torch.channels_last).div_(255)
            indices = [prompt_index[p] for p in captions]
            with torch.set_grad_enabled(training):
                logits = pass_model(model, x, features[indices], masks[indices], device)
                if training:
                    loss = loss_fn(logits, x, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite training loss')
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                    optimizer.step()
                    state['updates'] += 1
                    state['loss_sum'] += loss.item() * len(raw)
                else:
                    add_metrics(state['val_totals'], logits, x, y, variant)
            state['offset'] += len(raw)
            if time.monotonic() - tick >= args.checkpoint_seconds:
                save()
                tick = time.monotonic()

        if state['offset'] != len(data):
            raise RuntimeError('Incomplete source coverage')
        if training:
            state.update(phase='validation', offset=0)
        else:
            report = validation_report(state['val_totals'])
            check_raw(history[epoch], report)
            if report['repaired']['sources'] != len(data) or state['updates'] != history[epoch]['updates']:
                raise RuntimeError('Validation coverage or update count differs from the LLaVA run')
            report.update(epoch=epoch+1, updates=state['updates'], training_sources=len(train_data),
                          train_loss=state['loss_sum']/len(train_data))
            state['history'].append(report)
            score = report['repaired']['macro_stroke_f1']
            if state['best'] is None or score > state['best']['score']:
                selected_weights = {k: v.detach().to('cpu', copy=True) for k,v in model.state_dict().items()}
                state['best'] = dict(model=selected_weights, epoch=epoch+1, threshold=report['threshold'],
                                     score=score, validation=report)
            state.update(phase='train', epoch=epoch+1, offset=0, loss_sum=0., val_totals=init_totals())
            print(json.dumps(dict(event='validation', epoch=epoch+1, threshold=report['threshold'],
                                  raw=report['raw'], repaired=report['repaired'])), flush=True)
        save()
        if not training:
            publish_selection()
        tick = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'runs/llava_repair_80_10_10/training.json')
    parser.add_argument('--db', type=Path, default=ROOT/'data/quickdraw_80_10_10/sketches.sqlite3')
    parser.add_argument('--weights', type=Path, default=ROOT/'runs/weights/sd15')
    parser.add_argument('--out', type=Path, default=ROOT/'runs/vit_repair_80_10_10')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--checkpoint-seconds', type=float, default=45.)
    args = parser.parse_args()
    if args.workers < 0 or args.checkpoint_seconds <= 0:
        parser.error('Expected nonnegative workers and a positive checkpoint interval')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == '__main__':
    main()
