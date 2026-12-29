"""Run, resume, audit and score the full frozen QuickDraw ControlNet comparison."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/llava_test_comparison'


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.json.partial')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def run_full(run, chunk_size):
    work = run/'full_run'
    chunks = work/'chunks'
    logs = work/'logs'
    chunks.mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    full = run/'test_cases.jsonl'
    cohort = json.loads((run/'test_cohort.json').read_text())
    lines = full.read_bytes().splitlines(keepends=True)
    if len(lines) != cohort['test_sources'] or len(lines) != 10400 or sha256(full) != cohort['test_cases_sha256']:
        raise ValueError('Test cohort size or SHA-256 does not match the frozen manifest')
    if sha256(run/'panel.jsonl') != cohort['panel_sha256']:
        raise ValueError('Unexpected original generation panel')
    metrics = run/('generation_metrics_' + full.stem)
    state_path = work/'status.json'
    previous = json.loads(state_path.read_text()) if state_path.exists() else {}
    recipe = dict(full_manifest_sha256=cohort['test_cases_sha256'], chunk_size=chunk_size,
                  arms=['raw','llava','vit','published','published_gan','classical','clean'],
                  sources=len(lines), expected_outputs=len(lines)*7)
    if previous and previous['recipe'] != recipe:
        raise ValueError('The saved full run has a different manifest or chunk configuration')
    state = dict(recipe=recipe, status='running', started_unix=previous.get('started_unix', time.time()),
                 resumed_unix=time.time(), pid=os.getpid(), committed_sources=0)

    def update(**fields):
        state.update(fields, updated_unix=time.time())
        write_json(state_path, state)

    def stage(name, script, args):
        log = logs/(name + '.log')
        command = [sys.executable, '-u', str(ROOT/'experiment'/script), *map(str, args)]
        for attempt in range(1, 4):
            update(stage=name, attempt=attempt, stage_log=str(log.relative_to(run)))
            with log.open('a') as handle:
                print(f'\nRun attempt {attempt} at {time.strftime("%Y-%m-%d %H:%M:%S %z")}', file=handle, flush=True)
                result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                return
            if attempt < 3:
                time.sleep(15 * attempt)
        raise RuntimeError(f'{name} failed after three attempts (exit {result.returncode}). See {log}')

    try:
        # Each chunk renders all seven conditions for the same source drawings.
        # Re-running an earlier chunk validates and skips committed image/JSON pairs.
        for start in range(0, len(lines), chunk_size):
            end = min(start + chunk_size, len(lines))
            stem = f'full_{start:05d}_{end:05d}'
            part = chunks/(stem+'.jsonl')
            content = b''.join(lines[start:end])
            if not part.exists() or part.read_bytes() != content:
                temporary = part.with_suffix('.jsonl.partial')
                temporary.write_bytes(content)
                temporary.replace(part)
            progress = run/'generation'/(stem+'_progress.json')
            update(stage=stem, source_start=start, source_end=end,
                   chunk_progress=str(progress.relative_to(run)))
            receipt = chunks/(stem+'.verified.json')
            if receipt.exists():
                from score_test_generations import paired_cases
                try:
                    accepted, excluded = paired_cases(run, [json.loads(line) for line in lines[start:end]])
                    if len(accepted)+len(excluded) == end-start:
                        update(committed_sources=end)
                        continue
                except (OSError, KeyError, ValueError, TypeError):
                    pass
            stage(stem, 'generate_llava_test.py', ['--run', run, '--manifest', part, '--batch-size', '1'])
            from score_test_generations import paired_cases
            accepted, excluded = paired_cases(run, [json.loads(line) for line in lines[start:end]])
            if len(accepted)+len(excluded) != end-start:
                raise RuntimeError(f'Incomplete chunk {stem}')
            write_json(receipt, dict(manifest_sha256=sha256(part), sources=end-start,
                                     matched_sources=len(accepted), jointly_flagged=len(excluded),
                                     verified_unix=time.time()))
            update(committed_sources=end)
        stage('scoring', 'score_test_generations.py', ['--run',run,'--cases',full,'--out',metrics])
        stage('gallery', 'compare_test_gallery.py', ['--run',run,'--cases',full,'--metrics',metrics])
        stage('report', 'report_full_test.py', ['--run',run])
        if not (metrics/'REPORT.md').is_file():
            raise RuntimeError('Full comparison report was not created')
        update(status='complete', stage='complete', report=str((metrics/'REPORT.md').relative_to(run)))
    except BaseException as exc:
        update(status='interrupted', error=str(exc))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=RUN)
    p.add_argument('--chunk-size', default=100, type=int)
    args = p.parse_args()
    if args.chunk_size < 1:
        p.error('Chunk size must be positive')
    run = args.run.resolve()
    work = run/'full_run'
    work.mkdir(parents=True, exist_ok=True)
    with (work/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (work/'supervisor.log').open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                run_full(run, args.chunk_size)
            except BaseException:
                import traceback
                traceback.print_exc()
                raise


if __name__ == '__main__':
    main()
