"""Serial encoder comparison: D0, D2, D4 for seed 42, then repeat for seed 43."""
import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNS = {'local': Path('H:/code_space/b1-uniattn/runs'),
        'exp_3090': Path('/root/data-fs/b1-uniattn/runs')}
MODES = {'d0': 'shared', 'd2': 'split_layer1', 'd4': 'independent'}


@dataclass(frozen=True)
class Job:
    config: Path
    output: Path
    demo: bool

    @property
    def log(self):
        return self.output.parent / '_logs' / (self.output.name + '.log')

    def command(self):
        cmd = [sys.executable, '-u', '-m', 'b1_uniattn.train', '--config', str(self.config),
               '--output', str(self.output), '--below-normal']
        return cmd + (['--stop-epoch', '1'] if self.demo else [])


def plan(root, runs, remote, name, variants, demo):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('Invalid experiment name')
    if not variants or len(set(variants)) != len(variants) or any(v not in MODES for v in variants):
        raise ValueError('Expected unique variants from d0,d2,d4')
    jobs = []
    reference = None
    suffix = '_3090' if remote else ''
    for seed in (42, 43):
        for variant in variants:
            path = root / 'configs' / f'v1_fpn_fast_{variant}_s{seed}{suffix}.json'
            cfg = json.loads(path.read_text(encoding='utf-8'))
            training = cfg['training']
            if (training.pop('seed') != seed or cfg['encoder'].pop('sharing', 'shared') != MODES[variant]
                    or training['epochs'] != 230 or training['lr_schedule']['floor'] != 0.01):
                raise ValueError(f'Unexpected encoder, seed or training schedule in {path}')
            training.pop('output_dir')
            if reference is None:
                reference = cfg
            elif reference != cfg:
                raise ValueError(f'Unpaired experiment settings in {path}')
            output = runs / (f'{name}_{variant}_s{seed}' + ('_smoke' if demo else ''))
            jobs.append(Job(path, output, demo))
    return jobs


def verify(job):
    """Check the trainer's actual completion artifacts before advancing the queue."""
    out = job.output
    epoch = 1 if job.demo else 230
    with (out / 'metrics.jsonl').open(encoding='utf-8') as f:
        last = json.loads(next(iter(deque(f, maxlen=1)), '{}'))
    if (last.get('epoch') != epoch or last.get('global_step') != 555 * epoch
            or not math.isfinite(last['train']['loss'])):
        raise ValueError(f'Incomplete or invalid final metrics in {out}')
    for role in (('last', 'ema') if job.demo else ('last', 'ema', 'ema_best')):
        if not (out / f'checkpoint_{role}.pt').stat().st_size:
            raise ValueError(f'Empty {role} checkpoint in {out}')
    if not job.demo:
        ema4 = None
        for role in ('last', 'ema_best', 'ema'):
            for steps in (2, 4):
                path = out / 'final' / f'{role}_{steps}steps.json'
                report = json.loads(path.read_text(encoding='utf-8'))
                summary = report['summary']
                cases = report['cases']
                if (summary['num_samples'] != 829 or len(cases) != 829
                        or len({c['sample_uid'] for c in cases}) != 829
                        or summary['pose_steps'] != steps or summary['seed'] != 2026
                        or not math.isfinite(summary['point_tre_mm']['mean'])):
                    raise ValueError(f'Invalid final evaluation in {path}')
                if role == 'ema' and steps == 4:
                    ema4 = summary['point_tre_mm']['mean']
        return ema4


def execute(root, jobs):
    # Preflight the entire matrix, including later stages, before creating any logs.
    for job in jobs:
        if job.output.exists() or job.log.exists():
            raise FileExistsError(f'Refusing existing output or log for {job.output.name}')
    for index, job in enumerate(jobs, 1):
        print(f'Stage {index}/{len(jobs)}: {job.output.name} log={job.log}', flush=True)
        try:
            job.log.parent.mkdir(parents=True, exist_ok=True)
            with job.log.open('x', encoding='utf-8') as log:
                proc = subprocess.run(job.command(), cwd=root, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f'exit code {proc.returncode}')
            ema4 = verify(job)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise RuntimeError(f'Queue stopped: {job.output.name}: {exc} (see {job.log})') from exc
        result = '' if job.demo else f' EMA4 mean TRE={ema4:.4f} mm'
        print(f'Verified {job.output.name}{result}', flush=True)
    print('All stages verified.', flush=True)


def interrupt(signum, frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=RUNS, required=True, help='Target of this process, not an SSH client')
    parser.add_argument('--name', default='encshare_v1', help='Prefix for all six output and log names')
    parser.add_argument('--variants', default='d0,d2,d4', help='Serial order within each seed')
    parser.add_argument('--demo', action='store_true', help='One epoch per job, separate _smoke outputs')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true', help='Launch trainers (default: preview only)')
    action.add_argument('--dry-run', action='store_true', help='Validate configs and print the queue only')
    args = parser.parse_args()
    try:
        jobs = plan(ROOT, RUNS[args.target], args.target == 'exp_3090',
                    args.name, args.variants.split(','), args.demo)
        if not args.run:
            for index, job in enumerate(jobs, 1):
                print(f'Stage {index}: {job.config.name} -> {job.output.as_posix()} '
                      f'epochs={1 if job.demo else 230} log={job.log.as_posix()}')
            return
        if (args.target == 'local') != (os.name == 'nt'):
            parser.error('Use local on Windows or exp_3090 on the Linux server via remote.ps1')
        signal.signal(signal.SIGTERM, interrupt)
        if hasattr(signal, 'SIGHUP'):
            signal.signal(signal.SIGHUP, interrupt)
        execute(ROOT, jobs)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
