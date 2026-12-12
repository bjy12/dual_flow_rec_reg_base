"""R0/R1 direct regression contracts, using synthetic CPU inputs only."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from b1_uniattn import evaluate
from b1_uniattn.checkpoint import load_model, save_snapshot
from b1_uniattn.config import model_config, read
from b1_uniattn.model import UniAttnModel
from b1_uniattn.pose_codec import encode


ROOT = Path(__file__).resolve().parents[1]


def config(name):
    return read(ROOT / 'configs' / f'v1_fpn_fast_{name}_s42_3090.json')


def make_model(name):
    torch.manual_seed(42)
    return UniAttnModel(config(name))


def batch():
    pre = torch.eye(4).expand(1, 5, 4, 4).clone()
    target = pre.clone()
    target[..., :3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    target[..., 0, 3] = 3.
    return dict(q_pre=encode(pre[..., :3, 3], pre[..., :3, :3]),
                q_intra=encode(target[..., :3, 3] / 30, target[..., :3, :3]),
                frame_pre_lps=pre, frame_intra_lps=target, object_t_matrix=target,
                normalization_scale_mm=torch.tensor([30.]), normalization_origin_mm=torch.zeros(1, 3),
                pre_mass_points=torch.randn(1, 5, 32, 3), pre_mass_weights=torch.ones(1, 5, 32),
                pre_spine_center=torch.zeros(1, 3), pre_drr_ap=torch.randn(1, 1, 256, 256),
                intra_drr_ap=torch.randn(1, 1, 256, 256), points_xyz_mm=torch.randn(1, 5, 128, 3))


class DirectPoseTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(51)

    def test_config_differences(self):
        for name, geo in [('r0', 0.), ('r1', .02)]:
            expected = config('e1')
            expected['pose_model'] = dict(arch='direct_regression', d_model=128)
            expected['loss_weights'] = dict(pose_mse=1., geo=geo)
            expected['training']['output_dir'] = f'/root/data-fs/b1-uniattn/runs/v1_fpn_fast_{name}_s42'
            expected['validation'].update(pose_steps=0, log_steps=[0], final_steps=[0])
            self.assertEqual(config(name), expected)

    def test_invalid_config(self):
        for section, key, value in [
                ('pose_model', 'depth', 4), ('pose_model', 'd_model', 64),
                ('aux_head', 'hidden_dim', False), ('loss_weights', 'geo', -1),
                ('loss_weights', 'geo', float('nan')), ('loss_weights', 'pose_mse', 0),
                ('loss_weights', 'pose_fm', 0), ('validation', 'pose_steps', False),
                ('validation', 'pose_steps', 2), ('validation', 'log_steps', [0, 2]),
                ('validation', 'final_steps', [False])]:
            cfg = config('r0')
            cfg[section][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                model_config(cfg)
        cfg = config('r0')
        with self.assertRaises(ValueError):
            model_config(cfg | {'flow_source': {'type': 'gaussian'}})
        del cfg['aux_head']
        with self.assertRaises(ValueError):
            model_config(cfg)

    @torch.no_grad()
    def test_initialization_and_e1_parity(self):
        r0, r1, e1 = map(make_model, ('r0', 'r1', 'e1'))
        self.assertIsNone(r0.pose_flow)
        self.assertFalse(any(k.startswith('pose_flow.') for k in r0.state_dict()))
        self.assertEqual(sum(p.numel() for p in r0.aux_head.parameters()), 68617)
        torch.testing.assert_close(r0.state_dict(), r1.state_dict(), atol=0, rtol=0)
        for part in ('encoder', 'condition'):
            torch.testing.assert_close(getattr(r0, part).state_dict(), getattr(e1, part).state_dict(),
                                       atol=0, rtol=0)
        data = batch()
        direct = r0.eval().predict_pose(data, 0)
        self.assertTrue(torch.equal(direct['q_intra'], data['q_pre']))
        # Compare nontrivial predictions, not just the zero-initialized residual.
        e1.aux_head[-1].weight.normal_(std=.01)
        r0.aux_head.load_state_dict(e1.aux_head.state_dict())
        expected = e1.eval().predict_pose(data, 0)
        for _ in range(2):
            torch.testing.assert_close(r0.predict_pose(data, 0), expected, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, 'pose_steps=0'):
            r0.predict_pose(data, 2)

    def test_losses_rng_and_gradients(self):
        data = batch()
        residual = data['q_pre'] - data['q_intra']
        mse = residual.square().mean()
        for name, weight in [('r0', 0.), ('r1', .02)]:
            model = make_model(name)
            rng = torch.get_rng_state()
            terms = model(data)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(set(terms), {'loss', 'pose_mse', 'centroid_mm', 'geo', 'degenerate_fraction'})
            torch.testing.assert_close(terms['pose_mse'], mse)
            torch.testing.assert_close(terms['geo'], torch.tensor(90.))
            torch.testing.assert_close(terms['centroid_mm'], torch.tensor(3.))
            torch.testing.assert_close(terms['loss'], mse + weight * 90)
            terms['loss'].backward()
            head = model.aux_head[-1]
            self.assertGreater(head.weight.grad.abs().max().item(), 0)
            mse_grad = 2 * residual.mean((0, 1)) / 9
            if name == 'r0':
                torch.testing.assert_close(head.bias.grad, mse_grad)
            else:
                self.assertGreater((head.bias.grad - mse_grad).abs().max().item(), 0)
            for part in (model.encoder, model.condition):
                self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in part.parameters()))
            with torch.no_grad():
                head.weight.normal_(std=.01)
            model.zero_grad(set_to_none=True)
            model(data)['loss'].backward()
            for part in (model.encoder, model.condition, model.aux_head):
                grads = [p.grad for p in part.parameters() if p.grad is not None]
                self.assertTrue(all(g.isfinite().all() for g in grads))
                self.assertTrue(any(g.count_nonzero() for g in grads))

    @torch.no_grad()
    def test_checkpoint_and_eval_cli(self):
        data = batch()

        class SyntheticDataset(list):
            evaluation = True
            normalization_mode = 'stored'
            normalization = {'mode': 'stored'}

        sample = {k: v[0] for k, v in data.items()}
        dataset = SyntheticDataset([dict(sample, dataset_index=0, sample_uid='synthetic')])
        for name in ('r0', 'r1'):
            model = make_model(name).eval()
            model.aux_head[-1].weight.normal_(std=.01)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'snapshot.pt'
                save_snapshot(path, model, model.config, 0, 0)
                restored, _ = load_model(path, torch.device('cpu'), ROOT)
                torch.testing.assert_close(restored.predict_pose(data, 0), model.predict_pose(data, 0),
                                           atol=0, rtol=0)
                args = ['evaluate', '--checkpoint', str(path), '--device', 'cpu', '--output', folder]
                with patch.object(sys, 'argv', args), patch.object(evaluate.UniAttnDataset, 'from_config',
                        return_value=dataset), patch.object(evaluate, '_make_batch_noise') as noise:
                    evaluate.main()
                    noise.assert_not_called()
                result = json.loads((Path(folder) / 'validation_0steps.json').read_text())
                self.assertEqual(result['summary']['source'], 'direct_regression')
                self.assertEqual(result['summary']['pose_steps'], 0)
                self.assertIsNone(result['summary']['seed'])
                self.assertIsNone(result['cases'][0]['seed'])
