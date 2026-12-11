"""E1/E2 contracts on CPU, with synthetic inputs."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from b1_uniattn.checkpoint import load_model, save_snapshot
from b1_uniattn.config import model_config, read
from b1_uniattn.model import UniAttnModel
from b1_uniattn.pose_codec import decode, encode, perturb_q, rotation_error_rad
from scripts import train_ablation


ROOT = Path(__file__).resolve().parents[1]


def config(variant):
    return read(ROOT / 'configs' / f'v1_fpn_fast_{variant}_s42_3090.json')


def batch():
    torch.manual_seed(51)
    pre = torch.eye(4).expand(1, 5, 4, 4).clone()
    q = encode(pre[..., :3, 3], pre[..., :3, :3])
    return dict(q_pre=q, q_intra=q + .2, frame_pre_lps=pre, object_t_matrix=pre,
                normalization_scale_mm=torch.tensor([29.01]), normalization_origin_mm=torch.zeros(1, 3),
                pre_mass_points=torch.randn(1, 5, 32, 3), pre_mass_weights=torch.ones(1, 5, 32),
                pre_spine_center=torch.zeros(1, 3), pre_drr_ap=torch.randn(1, 1, 256, 256),
                intra_drr_ap=torch.randn(1, 1, 256, 256))


class PoseAuxTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_config_differences(self):
        for variant in ('e1', 'e2'):
            expected = config('a2_nosa')
            expected['pose_model']['adaln_cond'] = 'time_m_g'
            expected['aux_head'] = {'hidden_dim': 256}
            expected['loss_weights']['aux'] = 1.0
            expected['training']['output_dir'] = f'/root/data-fs/b1-uniattn/runs/v1_fpn_fast_{variant}_s42'
            expected['validation']['final_steps'] = [0, 2, 4]
            if variant == 'e2':
                expected['flow_source'] = dict(type='aux_structured', global_mm=[.4, 2., .7],
                                               local_mm=[.5, .9, .55], rotation_deg=1.2)
            self.assertEqual(config(variant), expected)

    def test_invalid_config(self):
        for section, key, value in [
                ('flow_source', 'global_mm', [0, 1]), ('flow_source', 'local_mm', [-1, 1, 1]),
                ('flow_source', 'rotation_deg', math.nan), ('flow_source', 'type', 'unknown'),
                ('loss_weights', 'aux', 0), ('loss_weights', 'aux', None),
                ('aux_head', 'hidden_dim', True), ('validation', 'pose_steps', 0),
                ('pose_model', 'arch', 'dual_expert')]:
            cfg = config('e2')
            cfg[section][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                model_config(cfg)
        cfg = config('a2_nosa')
        for change in [dict(flow_source=config('e2')['flow_source']),
                       dict(validation=cfg['validation'] | {'log_steps': [0, 4]}),
                       dict(aux_head=dict(hidden_dim=256))]:
            with self.assertRaises(ValueError):
                model_config(cfg | change)

    def test_initialization_isolation_and_cache(self):
        model = UniAttnModel(config('e1')).eval()
        flow = model.pose_flow
        self.assertEqual(sum(p.numel() for p in flow.parameters()), 2417545)
        self.assertEqual(sum(p.numel() for p in model.aux_head.parameters()), 68617)
        x, pre = torch.randn(2, 5, 9), torch.randn(2, 5, 9)
        m, g = torch.randn(2, 5, 128), torch.randn(2, 128)
        self.assertTrue(torch.equal(model.aux_pose(m, g, pre), pre))
        with torch.no_grad():
            for block in flow.blocks:
                self.assertEqual(block.adaln[1].weight.shape, (768, 384))
                for i in (2, 5):
                    self.assertEqual(block.adaln[1].weight.chunk(6)[i].count_nonzero(), 0)
                    gate = block.adaln[1].bias.chunk(6)[i]
                    self.assertEqual(gate.count_nonzero(), 0)
                    gate.fill_(.3)
            changed = x.clone()
            changed[:, 2] += 1
            t = torch.rand(2)
            diff = flow(x, t, m, g, pre) - flow(changed, t, m, g, pre)
            self.assertEqual(diff[:, [0, 1, 3, 4]].count_nonzero(), 0)
            manual = x
            for i in range(4):
                manual = manual + flow(manual, torch.full((2,), i / 4), m, g, pre) / 4
            torch.testing.assert_close(flow.integrate(x, m, g, pre, 4), manual, atol=1e-6, rtol=0)

    def test_zero_noise_and_world_rotation(self):
        q = torch.randn(3, 5, 9, dtype=torch.float64)
        p, rotation, _ = decode(q)
        zero = torch.zeros_like(p)
        projected, _ = perturb_q(q, zero, zero)
        torch.testing.assert_close(projected, encode(p, rotation))
        v = zero.clone()
        v[..., 2] = math.pi / 2
        turned, _ = perturb_q(q, zero, v)
        z90 = q.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        torch.testing.assert_close(turned, encode(p, z90 @ rotation))
        _, r, invalid = decode(turned)
        self.assertFalse(invalid.any())
        torch.testing.assert_close(r.det(), torch.ones_like(r.det()))

    def test_noise_statistics(self):
        model = UniAttnModel(config('e2'))
        n = 100000
        q = encode(torch.zeros(n, 5, 3), torch.eye(3).expand(n, 5, 3, 3))
        eps = torch.randn_like(q)
        scales = torch.linspace(25, 35, n)
        result = model.flow_source(q, eps, scales)
        self.assertTrue(torch.equal(result, model.flow_source(q, eps, scales)))
        translation = result[..., :3] * scales[:, None, None]
        global_var = torch.tensor([.4, 2., .7]).square()
        local_var = torch.tensor([.5, .9, .55]).square()
        for axis in range(3):
            cov = global_var[axis] + torch.eye(5) * local_var[axis]
            torch.testing.assert_close(translation[..., axis].T.cov(), cov, rtol=.03, atol=.003)
        _, rotated, _ = decode(result)
        angle = rotation_error_rad(rotated, torch.eye(3)).rad2deg().mean().item()
        self.assertAlmostEqual(angle, math.sqrt(8 / math.pi) * 1.2, delta=.02)

    def test_gradient_paths(self):
        model = UniAttnModel(config('e2'))
        data = batch()
        terms = model(data)
        torch.testing.assert_close(terms['aux'], (data['q_pre'] - data['q_intra']).square().mean())
        torch.testing.assert_close(terms['loss'], terms['pose_fm'] + .02 * terms['geo'] + terms['aux'])
        self.assertFalse(terms['aux_centroid_mm'].requires_grad)
        (terms['pose_fm'] + .02 * terms['geo']).backward()
        self.assertTrue(all(p.grad is None for p in model.aux_head.parameters()))
        # After the zero-initialized output layer moves, aux alone trains both encoders.
        with torch.no_grad():
            model.aux_head[-1].weight.normal_(std=.01)
        model.zero_grad(set_to_none=True)
        model(data)['aux'].backward()
        for module in (model.aux_head, model.encoder, model.condition):
            self.assertTrue(any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
                                for p in module.parameters()))

    @torch.no_grad()
    def test_predict_and_checkpoint(self):
        data = batch()
        eps = torch.zeros_like(data['q_pre'])
        for variant in ('e1', 'e2'):
            cfg = config(variant)
            model = UniAttnModel(cfg).eval()
            model.aux_head[-1].bias.normal_(std=.03)
            m, g = model.encode(data)
            q_aux = model.aux_pose(m, g, data['q_pre'])
            direct = model.predict_pose(data, 0, eps)
            torch.testing.assert_close(direct, model.decode_prediction(q_aux, data), atol=0, rtol=0)
            x0 = eps if variant == 'e1' else encode(*decode(q_aux)[:2])
            torch.testing.assert_close(model.predict_pose(data, 2, eps)['q_intra'],
                                       model.pose_flow.integrate(x0, m, g, data['q_pre'], 2))
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'snapshot.pt'
                save_snapshot(path, model, cfg, 1, 555)
                restored, _ = load_model(path, torch.device('cpu'), ROOT)
                for steps in (0, 2, 4):
                    torch.testing.assert_close(restored.predict_pose(data, steps, eps),
                                               model.predict_pose(data, steps, eps), atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, 'aux_head'):
            UniAttnModel(config('a2_nosa')).eval().predict_pose(data, 0, eps)

    def test_launcher(self):
        for args, expected in [([], [['a1_nosa'], ['a2_nosa'], ['a1_sa'], ['a2_sa']]),
                               (['--variants', 'e1,e2', '--demo', 'smoke', '--parallel-pairs'], [['e1', 'e2']])]:
            with patch.object(sys, 'argv', ['train_ablation.py', *args]), patch.object(train_ablation, 'run_group') as run:
                train_ablation.main()
            groups = [call.args[0] for call in run.call_args_list]
            self.assertEqual([[job[0] for job in group] for group in groups], expected)
            for group in groups:
                for name, command, output, _ in group:
                    self.assertTrue(command[command.index('--config') + 1].endswith(f'_{name}_s42_3090.json'))
                    self.assertEqual(command[command.index('--output') + 1], str(output))
                    if args:
                        self.assertEqual(command[-2:], ['--stop-epoch', '1'])
                        self.assertEqual(output.parent.name, 'smoke')
