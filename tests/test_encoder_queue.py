"""Exercise the serial scheduler with isolated CPU-only stand-ins for trainers."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import train_encoder_sharing as queue


# Exclusive creation catches overlapping workers without invoking the trainer.
WORKER = """
import argparse, json, os, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--config', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--below-normal', action='store_true', required=True)
p.add_argument('--stop-epoch', type=int)
a = p.parse_args()
cfg = json.loads(a.config.read_text(encoding='utf-8'))
out = a.output
out.mkdir(parents=True)
print(out.name, os.getpid(), flush=True)
started = time.time_ns()
lock = out.parent / 'active'
lock.touch(exist_ok=False)
time.sleep(0.04)
if 'fail_d0_s42' in out.name:
    raise SystemExit(7)
epoch = a.stop_epoch or cfg['training']['epochs']
(out / 'metrics.jsonl').write_text(json.dumps(dict(
    epoch=epoch, global_step=555*epoch, train={'loss': 1.0}))+'\\n')
for role in ('last','ema','ema_best'):
    (out / f'checkpoint_{role}.pt').write_text('fake')
if epoch == 230:
    (out / 'final').mkdir()
    for role in ('last','ema_best','ema'):
        for steps in (2,4):
            data = {'num_samples':829, 'pose_steps':steps, 'seed':2026, 'point_tre_mm':{'mean':1.0}}
            cases = [{'sample_uid':str(i)} for i in range(829)]
            if 'duplicate_d0_s42' in out.name:
                cases[0] = cases[1]
            (out / 'final' / f'{role}_{steps}steps.json').write_text(json.dumps({'summary':data, 'cases':cases}))
    if 'missing_d0_s43' in out.name:
        (out / 'final' / 'ema_4steps.json').unlink()
(out / 'times').write_text(json.dumps([started,time.time_ns()]))
lock.unlink()
"""


class EncoderQueueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / 'runs with spaces'
        self.worker = self.root / 'dummy worker.py'
        self.worker.write_text(WORKER, encoding='utf-8')

    def jobs(self, name='encshare_v1', demo=False, remote=False):
        return queue.plan(queue.ROOT, self.runs, remote, name, ['d0','d2','d4'], demo)

    def simulate(self, jobs):
        original = queue.Job.command

        def isolated_command(job):
            cmd = original(job)
            self.assertEqual(cmd[:4], [sys.executable, '-u', '-m', 'b1_uniattn.train'])
            return [sys.executable, '-I', str(self.worker), *cmd[4:]]

        with patch.object(queue.Job, 'command', isolated_command), redirect_stdout(io.StringIO()) as printed:
            queue.execute(self.root, jobs)
        return printed.getvalue()

    def test_config_mapping_and_output_isolation(self):
        for remote in (True, False):
            for demo in (True, False):
                order = ['d0_s42','d2_s42','d4_s42','d0_s43','d2_s43','d4_s43']
                for run, job in zip(order, self.jobs(demo=demo, remote=remote), strict=True):
                    suffix = '_3090' if remote else ''
                    self.assertEqual(job.config.name, f'v1_fpn_fast_{run}{suffix}.json')
                    name = f'encshare_v1_{run}' + ('_smoke' if demo else '')
                    self.assertEqual(job.output, self.runs / name)
                    self.assertEqual(job.log, self.runs / '_logs' / f'{name}.log')
                    self.assertEqual('--stop-epoch' in job.command(), demo)
                    if demo:
                        self.assertEqual(job.command()[-2:], ['--stop-epoch','1'])

    def test_preview_never_launches(self):
        for target, mode in (('local', []), ('exp_3090', ['--dry-run'])):
            with patch.object(sys, 'argv', ['queue', '--target', target, *mode]), \
                    patch.object(queue, 'execute') as execute, redirect_stdout(io.StringIO()) as printed:
                queue.main()
                execute.assert_not_called()
                self.assertEqual(printed.getvalue().count('Stage '), 6)

    def test_real_process_serial_order_and_feedback(self):
        for demo in (True, False):
            jobs = self.jobs(demo=demo)
            printed = self.simulate(jobs)
            self.assertEqual(printed.count('EMA4 mean TRE=1.0000 mm'), 0 if demo else 6)
            previous_end = 0
            for index, job in enumerate(jobs, 1):
                self.assertEqual(job.log.read_text().split()[0], job.output.name)
                start, end = json.loads((job.output / 'times').read_text())
                self.assertGreaterEqual(start, previous_end)
                previous_end = end
                self.assertEqual((job.output / 'final').exists(), not demo)
                if index < len(jobs):
                    self.assertLess(printed.index('Verified ' + job.output.name),
                                    printed.index(f'Stage {index + 1}/'))

    def test_failure_blocks_all_following_jobs(self):
        jobs = self.jobs('fail')
        with self.assertRaisesRegex(RuntimeError, 'fail_d0_s42: exit code 7'):
            self.simulate(jobs)
        self.assertFalse(any(job.log.exists() for job in jobs[1:]))

    def test_zero_exit_with_incomplete_evaluation_stops_queue(self):
        jobs = self.jobs('missing')
        with self.assertRaisesRegex(RuntimeError, 'ema_4steps.json'):
            self.simulate(jobs)
        self.assertTrue((jobs[2].output / 'times').exists())
        self.assertFalse(jobs[4].output.exists())

    def test_duplicate_sample_blocks_next_job(self):
        jobs = self.jobs('duplicate')
        with self.assertRaisesRegex(RuntimeError, 'Invalid final evaluation'):
            self.simulate(jobs)
        self.assertFalse(jobs[1].log.exists())

    def test_existing_late_stage_blocks_every_launch(self):
        for name, field in [('active', 'output'), ('prior', 'log')]:
            jobs = self.jobs(name)
            old = getattr(jobs[-1], field)
            old.parent.mkdir(exist_ok=True, parents=True)
            if field == 'output':
                old.mkdir()
            else:
                old.write_text('original')
            with patch.object(subprocess, 'Popen') as start, self.assertRaises(FileExistsError):
                queue.execute(self.root, jobs)
            start.assert_not_called()
            if field == 'log':
                self.assertEqual(old.read_text(), 'original')

    def test_invalid_selection_and_config_drift(self):
        for name, variants in [('../test',['d0']), ('test',['d2','d2']), ('test',['d1']), ('test',[])]:
            with self.assertRaises(ValueError):
                queue.plan(queue.ROOT, self.runs, False, name, variants, False)
        shutil.copytree(queue.ROOT / 'configs', self.root / 'configs')
        path = self.root / 'configs' / 'v1_fpn_fast_d4_s43.json'
        cfg = json.loads(path.read_text(encoding='utf-8'))
        cfg['training']['learning_rate'] = 0.5
        path.write_text(json.dumps(cfg), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            queue.plan(self.root, self.runs, False, 'trial', ['d0','d4'], False)
