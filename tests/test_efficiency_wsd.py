"""Efficiency, numerical and checkpoint regressions from the v2 training plan."""
import copy
import inspect
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from b1_uniattn import train
from b1_uniattn.config import full_fp32, model_config, read, runtime
from b1_uniattn.dataset import UniAttnDataset
from b1_uniattn.evaluate import evaluate, to_device
from b1_uniattn.model import UniAttnModel
from test_resume import REPO, small_config


class EfficiencyTest(unittest.TestCase):
    def setUp(self):
        self.cfg = read(REPO / 'configs/v1_fpn_s42.json')
        runtime(self.cfg)
        torch.manual_seed(42)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_t1_runtime_defaults_and_validation(self):
        base = copy.deepcopy(self.cfg)
        self.assertEqual(model_config(self.cfg), base)
        self.assertEqual(self.cfg, base)
        flags = torch.backends.cuda.matmul, torch.backends.cudnn
        self.assertFalse(any(f.allow_tf32 for f in flags))
        t = self.cfg['training']
        t['allow_tf32'] = True
        runtime(self.cfg)
        self.addCleanup(runtime, base)
        with self.assertRaises(ArithmeticError), full_fp32():
            self.assertFalse(any(f.allow_tf32 for f in flags))
            raise ArithmeticError
        self.assertTrue(all(f.allow_tf32 for f in flags))
        schedule = dict(type='wsd', decay_steps=2, decay_start=500, floor=0.1)
        invalid = dict(allow_tf32=[1], fused_adamw=[1], persistent_workers=[1],
                       prefetch_factor=[0, True, 1.5], state_snapshot_every_epochs=[False, 0],
                       lr_schedule=[None, {}, schedule | {'extra': 1}, schedule | {'type': 'cos'}])
        for key, values in dict(decay_steps=[-1, 1, False, 2.0], decay_start=[-1, 499, True],
                                floor=[-1, 2, True, float('nan'), float('inf')]).items():
            invalid['lr_schedule'].extend(schedule | {key: value} for value in values)
        for section, options in [('training', invalid), ('validation', dict(val_batch_size=[False, 0, None],
                                  interim_eval_raw=[1], interim_case_count=[False, 0, 1.5]))]:
            for key, values in options.items():
                for value in values:
                    with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                        model_config(base | {section: base[section] | {key: value}})
        for option in (dict(persistent_workers=True), dict(prefetch_factor=2)):
            with self.assertRaises(ValueError):
                model_config(base | {'training': t | {'num_workers': 0} | option})
        self.assertEqual(inspect.signature(evaluate).parameters['batch_size'].default, 1)
        self.assertEqual(inspect.signature(evaluate).parameters['num_workers'].default, 0)
        gen = torch.Generator().manual_seed(42)
        other = torch.Generator().manual_seed(42)
        loader = train.training_loader(range(17), base['training'], torch.device('cpu'), gen)
        original = DataLoader(range(17), batch_size=6, shuffle=True, generator=other, num_workers=4)
        self.assertFalse(loader.persistent_workers)
        self.assertIs(loader.generator, gen)
        self.assertEqual(list(loader.batch_sampler), list(original.batch_sampler))
        self.assertTrue(torch.equal(gen.get_state(), other.get_state()))
        for section, key in (('training', 'val_num_workers'), ('validation', 'val_batchsize')):
            path = self.tmp / f'{key}.json'
            path.write_text(json.dumps(base | {section: base[section] | {key: 1}}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Unknown'):
                read(path)
        for name in ('v1_fpn_s42', 'v1_fpn_s43', 'v1_fpn_fast_s42', 'v1_fpn_fast_s43'):
            for suffix in ('', '_3090'):
                read(REPO / 'configs' / f'{name}{suffix}.json')

    def test_cpu_evaluation_does_not_initialize_cuda(self):
        code = ('import torch, b1_uniattn.evaluate as e\n'
                'from unittest.mock import patch\n'
                'from b1_uniattn.config import read, runtime\n'
                'from b1_uniattn.dataset import UniAttnDataset\n'
                'from b1_uniattn.model import UniAttnModel\n'
                f'cfg = read(r"{REPO / "configs/v1_fpn_s42.json"}"); runtime(cfg)\n'
                'data = UniAttnDataset.from_config(cfg, split="validation", evaluation=True)\n'
                f'e.evaluate(UniAttnModel(cfg), data, torch.device("cpu"), 2, 2026, r"{self.tmp / "cpu.json"}", indices=[0])\n'
                'assert not torch.cuda.is_initialized()\n')
        ret = subprocess.run([sys.executable, '-c', code], cwd=REPO, capture_output=True, text=True)
        self.assertEqual(ret.returncode, 0, ret.stderr[-3000:])

    def test_t2_batch_metrics_order_rng(self):
        model = UniAttnModel(self.cfg)
        data = UniAttnDataset.from_config(self.cfg, split='validation', evaluation=True)
        indices = [5, 0, 4, 2, 1]
        reports = []
        for size, workers in [(1, 0), (4, 0), (4, 1)]:
            cpu = torch.get_rng_state()
            cuda = torch.cuda.get_rng_state_all()
            output = self.tmp / 'eval.json'
            summary = evaluate(model, data, torch.device('cpu'), 2, 2026, output, indices=indices,
                               save_pose=True, batch_size=size, num_workers=workers)
            self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
            torch.testing.assert_close(cuda, torch.cuda.get_rng_state_all(), atol=0, rtol=0)
            self.assertNotIn('selection_mean_tre_mm', summary)
            self.assertEqual(summary['eval_batch_size'], size)
            self.assertIn('inference_ms_per_batch', summary)
            self.assertEqual(summary['inference_ms_semantics'], 'latency_ms' if size == 1 else 'amortized_throughput_ms')
            rows = json.loads(output.read_text())['cases']
            self.assertEqual([r['dataset_index'] for r in rows], indices)
            reports.append(rows)
        for rows in reports[1:]:
            for row, ref in zip(rows, reports[0]):
                for k in ('point_tre_mm', 'per_vertebra_tre_mm', 'centroid_error_mm', 'rotation_deg'):
                    np.testing.assert_allclose(row[k], ref[k], atol=1e-3, rtol=0)
                self.assertEqual(row['degenerate'], ref['degenerate'])
                self.assertEqual(np.shape(row['pose_matrices']), (5, 4, 4))
                np.testing.assert_allclose(np.linalg.norm(row['centroid_delta_lps_mm'], axis=-1),
                                           row['centroid_error_mm'], rtol=1e-6)

    def test_metrics_identity_for_live_source(self):
        path = self.tmp / 'metrics.jsonl'
        saved = dict(epoch=1, global_step=4)
        old, latest = map(json.dumps, (saved, dict(epoch=2, global_step=8)))
        path.write_text(old + '\n' + latest + '\n' + '{"epoch":')
        train.verify_metrics(path, saved, cooldown=True)
        # A crash between the metrics row and the checkpoints leaves one extra row; the error says how to recover.
        path.write_text(old + '\n' + latest + '\n')
        with self.assertRaisesRegex(ValueError, 'delete the last metrics.jsonl line'):
            train.verify_metrics(path, saved, cooldown=False)
        for lines, cooldown in [([old, latest], False), ([old, old], True), ([latest], True),
                                ([json.dumps(dict(epoch=1, global_step=3))], True)]:
            path.write_text('\n'.join(lines))
            with self.assertRaisesRegex(ValueError, 'Metrics and checkpoint disagree'):
                train.verify_metrics(path, saved, cooldown)

    def check_ema(self, device):
        model = UniAttnModel(self.cfg).to(device)
        state = train.init_ema(model)
        expected = train.init_ema(model)
        buffers = dict(model.named_buffers())
        self.assertEqual(len(state.keys() & buffers.keys()), 2)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1)
            for b in buffers.values():
                b.zero_()
        pairs = train.ema_pairs(state, model)
        for step in (3, 9000):
            d = min(0.998, (1+step)/(10+step))
            for k, p in model.named_parameters():
                expected[k].mul_(d).add_(p.detach(), alpha=1-d)
            for k in expected.keys() & buffers.keys():
                expected[k].copy_(buffers[k])
            train.update_ema(state, model, 0.998, step, pairs)
            torch.testing.assert_close(state, expected, atol=0, rtol=0)

    def test_t3_cpu_ema(self):
        self.check_ema('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_t3_cuda_ema(self):
        self.check_ema('cuda')

    def test_t4_nonfinite_before_backward(self):
        model = torch.nn.Linear(1, 1)
        optimizer, scheduler = train.optimizer_for(model, self.cfg['training'], 0)
        original = train.init_ema(model)
        for value in (float('nan'), float('inf')):
            with patch.object(model, 'forward', return_value={'loss': model.weight.sum(), 'aux': torch.tensor(value)}):
                with self.assertRaisesRegex(RuntimeError, 'Nonfinite training loss'):
                    train.train_step(model, {}, optimizer, scheduler, 1)
            self.assertIsNone(model.weight.grad)
            torch.testing.assert_close(model.state_dict(), original, atol=0, rtol=0)

    def test_t5_wsd_boundaries(self):
        t = self.cfg['training'] | {'lr_schedule': dict(type='wsd', decay_start=4, decay_steps=5, floor=0.25)}
        for warmup in (0, 2):
            opt, scheduler = train.optimizer_for(torch.nn.Linear(1, 1), t, warmup)
            self.assertIsInstance(scheduler.lr_lambdas[0], types.FunctionType)
            self.assertEqual(scheduler.state_dict()['lr_lambdas'], [None])
            for i in range(11):
                expected = train.lr_factor(i, warmup, 4, 5, 0.25)
                self.assertEqual(opt.param_groups[0]['lr'], t['learning_rate'] * expected)
                if i in (0, 1, 3, 4, 6, 8, 10):
                    self.assertEqual(expected, {0: 0.5 if warmup else 1., 1: 1., 3: 1., 4: 1.,
                                                6: 0.625, 8: 0.25, 10: 0.25}[i])
                opt.step()
                scheduler.step()

    def test_t6a_persistent_order_and_rng(self):
        t = self.cfg['training'] | dict(num_workers=2, persistent_workers=True, prefetch_factor=2)
        def epochs(state, count):
            gen = torch.Generator()
            gen.set_state(state)
            loader = train.training_loader(range(23), t, torch.device('cpu'), gen)
            self.assertTrue(loader.persistent_workers)
            return [(torch.cat(list(loader)), gen.get_state()) for _ in range(count)]
        seed = torch.Generator().manual_seed(42).get_state()
        full = epochs(seed, 3)
        split = epochs(seed, 1)
        split.extend(epochs(split[0][1], 2))
        torch.testing.assert_close(split, full, atol=0, rtol=0)

    def tiny_config(self, **options):
        self.config_path = small_config(self.tmp)
        cfg = json.loads(self.config_path.read_text())
        cfg['training'].update(warmup_steps=1, state_snapshot_every_epochs=1, snapshot_every_epochs=None)
        cfg['validation'].update(options)
        self.config_path.write_text(json.dumps(cfg))
        return cfg

    def run_train(self, out, *args):
        argv = ['train', '--config', str(self.config_path), '--output', str(out), '--device', 'cpu', *map(str, args)]
        with patch('sys.argv', argv), redirect_stdout(io.StringIO()):
            train.main()

    @staticmethod
    def load(out, name='checkpoint_last.pt'):
        return torch.load(out / name, map_location='cpu', weights_only=False)

    @staticmethod
    def metrics(out):
        return [json.loads(line) for line in (out / 'metrics.jsonl').read_text().splitlines()]

    def compare_runs(self, a, b, roles):
        for role in roles:
            x, y = [self.load(out, f'checkpoint_{role}.pt') for out in (a, b)]
            for key in ('model_state', 'epoch', 'global_step', 'best_tre', 'shuffle_rng', 'torch_rng',
                        'scheduler_state', 'optimizer_state', 'cumulative_lr_sum'):
                if key in x:
                    torch.testing.assert_close(x[key], y[key], rtol=0, atol=0)

    def test_t6bde_cooldown_from_snapshot_and_legacy(self):
        cfg = self.tiny_config(interim_case_count=None, interim_eval_raw=False, val_batch_size=4)
        source, full, split = [self.tmp / name for name in ('stable', 'full', 'split')]
        self.run_train(source)
        self.assertEqual({p.stem for p in (source / 'final').iterdir()}, {'last_2steps', 'ema_best_2steps', 'ema_2steps'})
        self.assertFalse((source / 'checkpoint_best.pt').exists())
        self.assertTrue(all(r['validation'] is None and r['validation_ema'] for r in self.metrics(source)))
        timing = [r['timing'] for r in self.metrics(source)]
        self.assertIsNone(timing[0]['prev_ckpt_sec'])
        self.assertTrue(all(t['prev_ckpt_sec'] > 0 for t in timing[1:]))
        def source_times():
            return {p: p.stat().st_mtime_ns for p in source.rglob('*') if p.is_file()}
        before = source_times()
        snap = source / 'snapshots/epoch0001_state.pt'
        branch = ['--cooldown-from', snap, '--decay-epochs', '3', '--decay-floor', '0.25']
        self.run_train(full, *branch)
        self.run_train(split, *branch, '--stop-epoch', '2')
        self.run_train(split, '--resume', split / 'checkpoint_last.pt')
        self.compare_runs(full, split, ('last', 'ema', 'ema_best'))
        self.assertEqual(before, source_times())
        peak = cfg['training']['learning_rate']
        rows = self.metrics(split)
        self.assertEqual([r['lr_start'] for r in rows], [peak, peak * .625, peak * .25])
        total = self.metrics(source)[0]['cumulative_lr_sum']
        for row in rows:
            self.assertEqual(row['lr_end'], row['lr_start'])
            total += row['lr_end']
            self.assertEqual(row['cumulative_lr_sum'], total)
        with self.assertRaisesRegex(ValueError, 'decayed WSD'):
            self.run_train(self.tmp / 'bad', '--resume', full / 'checkpoint_last.pt', '--until-epoch', 6)
        with self.assertRaisesRegex(ValueError, 'decayed WSD'):
            self.run_train(self.tmp / 'bad', '--cooldown-from', full / 'checkpoint_last.pt', '--decay-epochs', 3)
        with self.assertRaisesRegex(ValueError, 'new output'):
            self.run_train(source, *branch)
        for key in ('learning_rate', 'batch_size'):
            changed = copy.deepcopy(cfg)
            changed['training'][key] *= 2
            self.config_path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'Resume settings differ'):
                self.run_train(self.tmp / 'bad', *branch)
        self.config_path.write_text(json.dumps(cfg))
        saved = self.load(source)
        with self.assertRaisesRegex(ValueError, 'warmup'):
            train.cooldown_schedule(saved, cfg['training'] | {'warmup_steps': 3}, 2, 1)
        with self.assertRaisesRegex(ValueError, 'complete epochs'):
            train.cooldown_schedule(saved, cfg['training'], 2, 2)
        del saved['cumulative_lr_sum']
        torch.save(saved, source / 'checkpoint_last.pt')
        legacy = self.tmp / 'legacy'
        self.run_train(legacy, '--cooldown-from', source / 'checkpoint_last.pt', '--decay-epochs', 2)
        self.assertEqual(self.metrics(legacy)[0]['cumulative_lr_sum'], self.metrics(source)[-1]['cumulative_lr_sum'] + peak)

    def test_t6c_stop_does_not_trigger_validation(self):
        self.tiny_config(first_epoch=2, interim_case_count=None)
        split, full = self.tmp / 'split', self.tmp / 'full'
        self.run_train(split, '--stop-epoch', 1)
        self.assertFalse((split / 'validation').exists())
        self.assertFalse((split / 'checkpoint_best.pt').exists())
        self.run_train(split, '--resume', split / 'checkpoint_last.pt')
        self.run_train(full)
        self.compare_runs(full, split, ('last', 'best', 'ema', 'ema_best'))

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_t7_cuda_fused_step_and_fp32_evaluation(self):
        self.cfg['training'].update(allow_tf32=True, fused_adamw=True)
        runtime(self.cfg)
        self.addCleanup(runtime, read(REPO / 'configs/v1_fpn_s42.json'))
        device = torch.device('cuda')
        model = UniAttnModel(self.cfg).to(device)
        sample = UniAttnDataset.from_config(self.cfg)[0]
        batch = to_device({k: v[None] for k, v in sample.items() if torch.is_tensor(v)}, device)
        opt, sched = train.optimizer_for(model, self.cfg['training'], 0)
        self.assertTrue(opt.param_groups[0]['fused'])
        metrics = train.train_step(model, batch, opt, sched, 1)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertTrue(all(p.isfinite().all() for p in model.parameters()))
        data = UniAttnDataset.from_config(self.cfg, split='validation', evaluation=True)
        predict = model.predict_pose
        def checked(*args, **kwargs):
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            return predict(*args, **kwargs)
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        with patch.object(model, 'predict_pose', side_effect=checked):
            evaluate(model, data, device, 2, 2026, self.tmp / 'cuda.json', indices=[1, 0], batch_size=2)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        torch.testing.assert_close(cuda, torch.cuda.get_rng_state_all(), atol=0, rtol=0)
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(torch.backends.cudnn.allow_tf32)
