"""Unit tests for CrossAttnPoseFlow (Plan A 2x2 ablation) and config/checkpoint compatibility."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch

from b1_uniattn.checkpoint import load_model, save_checkpoint
from b1_uniattn.config import model_config, read
from b1_uniattn.model import UniAttnModel
from b1_uniattn.model.pose_flow import CrossAttnPoseFlow, PoseFlow, build_pose_flow
from b1_uniattn.train import optimizer_for, validation_due

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_3090_CONFIG = REPO_ROOT / 'configs/v1_fpn_fast_s42_3090.json'
ABLATION_CONFIGS = (
    ('a1_nosa', REPO_ROOT / 'configs/v1_fpn_fast_a1_nosa_s42_3090.json', 'time', False, 1_631_113),
    ('a2_nosa', REPO_ROOT / 'configs/v1_fpn_fast_a2_nosa_s42_3090.json', 'time_m', False, 1_647_497),
    ('a1_sa', REPO_ROOT / 'configs/v1_fpn_fast_a1_sa_s42_3090.json', 'time', True, 1_631_113),
    ('a2_sa', REPO_ROOT / 'configs/v1_fpn_fast_a2_sa_s42_3090.json', 'time_m', True, 1_647_497),
)


def _param_count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _activate_gates(model: CrossAttnPoseFlow, value: float = 0.5) -> None:
    d = model.d_model
    with torch.no_grad():
        for block in model.blocks:
            linear = block.adaln[1]
            for gate_idx in (2, 5):
                start = gate_idx * d
                linear.bias[start : start + d].fill_(value)


class CrossAttnPoseFlowTest(unittest.TestCase):
    def test_parameter_counts_and_masks(self):
        legacy = PoseFlow(d_model=128, depth=4, num_heads=4, ffn_dim=512)
        self.assertEqual(_param_count(legacy), 2_679_945)

        counts = {}
        for name, _, adaln_cond, pose_self_attn, expected in ABLATION_CONFIGS:
            flow = CrossAttnPoseFlow(
                d_model=128,
                depth=4,
                num_heads=4,
                ffn_dim=512,
                adaln_cond=adaln_cond,
                pose_self_attn=pose_self_attn,
            )
            counts[name] = _param_count(flow)
            self.assertEqual(counts[name], expected, name)
            self.assertEqual(flow.attention_mask.shape, (5, 11))
            self.assertTrue(flow.attention_mask[:, :6].all())
            if pose_self_attn:
                self.assertTrue(flow.attention_mask[:, 6:].all())
            else:
                self.assertTrue(torch.equal(flow.attention_mask[:, 6:], torch.eye(5, dtype=torch.bool)))
            self.assertEqual(hasattr(flow, 'cond_m_proj'), adaln_cond == 'time_m')

        self.assertEqual(counts['a1_nosa'], counts['a1_sa'])
        self.assertEqual(counts['a2_nosa'], counts['a2_sa'])
        self.assertEqual(counts['a2_nosa'] - counts['a1_nosa'], 16_384)
        self.assertEqual(counts['a2_sa'] - counts['a1_sa'], 16_384)

    def test_nosa_zero_leakage_and_sa_connectivity(self):
        torch.manual_seed(123)
        b, d = 2, 128
        x_t = torch.randn(b, 5, 9)
        q_pre = torch.randn(b, 5, 9)
        t = torch.tensor([0.25, 0.75])
        m = torch.randn(b, 5, d)
        g = torch.randn(b, d)
        x_t_perturbed = x_t.clone()
        x_t_perturbed[:, 2] += 1.5
        others = [0, 1, 3, 4]

        for name, _, adaln_cond, pose_self_attn, _ in ABLATION_CONFIGS:
            torch.manual_seed(42)
            flow = CrossAttnPoseFlow(
                d_model=d,
                depth=4,
                num_heads=4,
                ffn_dim=512,
                adaln_cond=adaln_cond,
                pose_self_attn=pose_self_attn,
            ).eval()
            _activate_gates(flow, 0.5)
            with torch.no_grad():
                v1 = flow(x_t, t, m, g, q_pre)
                v2 = flow(x_t_perturbed, t, m, g, q_pre)
            delta_others = (v2[:, others] - v1[:, others]).abs().max().item()
            if pose_self_attn:
                self.assertGreater(delta_others, 1e-4, f'{name} should propagate across vertebrae')
            else:
                self.assertEqual(delta_others, 0.0, f'{name} leaked across vertebrae')

    def test_kv_cache_equivalence_in_integrate(self):
        torch.manual_seed(7)
        b, d = 2, 128
        x0 = torch.randn(b, 5, 9)
        q_pre = torch.randn(b, 5, 9)
        m = torch.randn(b, 5, d)
        g = torch.randn(b, d)

        for name, _, adaln_cond, pose_self_attn, _ in ABLATION_CONFIGS:
            torch.manual_seed(99)
            flow = CrossAttnPoseFlow(
                d_model=d,
                depth=4,
                num_heads=4,
                ffn_dim=512,
                adaln_cond=adaln_cond,
                pose_self_attn=pose_self_attn,
            ).eval()
            _activate_gates(flow, 0.3)
            with torch.no_grad():
                cached = flow.integrate(x0, m, g, q_pre, n_steps=4)
                manual = x0.clone()
                for step in range(4):
                    time = torch.full((b,), step / 4, dtype=manual.dtype)
                    manual = manual + flow(manual, time, m, g, q_pre) / 4
            torch.testing.assert_close(cached, manual, atol=1e-6, rtol=0, msg=name)

    def test_gradient_flow_step0_and_step1(self):
        b, d = 2, 128
        for name, _, adaln_cond, pose_self_attn, _ in ABLATION_CONFIGS:
            torch.manual_seed(11)
            flow = CrossAttnPoseFlow(
                d_model=d,
                depth=4,
                num_heads=4,
                ffn_dim=512,
                adaln_cond=adaln_cond,
                pose_self_attn=pose_self_attn,
            )
            opt = torch.optim.AdamW(flow.parameters(), lr=1e-3)

            # Step 0: all registered parameters receive finite non-None gradients.
            x_t = torch.randn(b, 5, 9, requires_grad=True)
            q_pre = torch.randn(b, 5, 9, requires_grad=True)
            t = torch.rand(b)
            m = torch.randn(b, 5, d, requires_grad=True)
            g = torch.randn(b, d, requires_grad=True)
            target = torch.randn(b, 5, 9)
            loss = (flow(x_t, t, m, g, q_pre) - target).square().mean()
            loss.backward()
            for pname, param in flow.named_parameters():
                self.assertIsNotNone(param.grad, f'{name}:{pname}')
                self.assertTrue(param.grad.isfinite().all(), f'{name}:{pname}')
            opt.step()
            opt.zero_grad(set_to_none=True)

            # Step 1: after gates move off zero, all inputs and key projections receive non-zero gradients.
            x_t = torch.randn(b, 5, 9, requires_grad=True)
            q_pre = torch.randn(b, 5, 9, requires_grad=True)
            t = torch.rand(b)
            m = torch.randn(b, 5, d, requires_grad=True)
            g = torch.randn(b, d, requires_grad=True)
            loss = (flow(x_t, t, m, g, q_pre) - target).square().mean()
            loss.backward()
            for tensor_name, tensor in (('m', m), ('g', g), ('q_pre', q_pre), ('x_t', x_t)):
                self.assertIsNotNone(tensor.grad, f'{name}:{tensor_name}')
                self.assertTrue(tensor.grad.isfinite().all(), f'{name}:{tensor_name}')
                self.assertGreater(tensor.grad.abs().max().item(), 0.0, f'{name}:{tensor_name}')
            for pname, param in flow.named_parameters():
                self.assertIsNotNone(param.grad, f'{name}:{pname}')
                self.assertTrue(param.grad.isfinite().all(), f'{name}:{pname}')
                self.assertGreater(param.grad.abs().max().item(), 0.0, f'{name}:{pname}')

    def test_legacy_factory_zero_regression(self):
        legacy_cfg = dict(d_model=128, depth=4, num_heads=4, ffn_dim=512)
        torch.manual_seed(2026)
        direct = PoseFlow(**legacy_cfg)
        torch.manual_seed(2026)
        via_factory = build_pose_flow(**legacy_cfg)
        self.assertIsInstance(via_factory, PoseFlow)
        self.assertEqual(list(direct.state_dict().keys()), list(via_factory.state_dict().keys()))
        torch.testing.assert_close(direct.state_dict(), via_factory.state_dict(), atol=0, rtol=0)

    def test_config_validation_and_legacy_pointnet_compatibility(self):
        base = json.loads(BASE_3090_CONFIG.read_text(encoding='utf-8'))

        # Legacy config with pointnet passes and does not inject 'arch'.
        legacy_with_pointnet = copy.deepcopy(base)
        legacy_with_pointnet['pose_model']['pointnet'] = {'hidden_dim': 64}
        parsed = model_config(legacy_with_pointnet)
        self.assertNotIn('pointnet', parsed['pose_model'])
        self.assertNotIn('arch', parsed['pose_model'])

        invalid_cases = [
            # dual_expert with cross_attn_dit keys
            dict(d_model=128, depth=4, num_heads=4, ffn_dim=512, adaln_cond='time'),
            # dual_expert missing required key
            dict(d_model=128, depth=4, num_heads=4),
            # unknown arch
            dict(arch='unknown', d_model=128, depth=4, num_heads=4, ffn_dim=512),
            # invalid adaln_cond (including removed time_mg)
            dict(arch='cross_attn_dit', d_model=128, depth=4, num_heads=4, ffn_dim=512,
                 adaln_cond='time_mg', pose_self_attn=False),
            # non-bool pose_self_attn
            dict(arch='cross_attn_dit', d_model=128, depth=4, num_heads=4, ffn_dim=512,
                 adaln_cond='time', pose_self_attn=1),
            # missing field in cross_attn_dit
            dict(arch='cross_attn_dit', d_model=128, depth=4, num_heads=4, ffn_dim=512,
                 adaln_cond='time'),
        ]
        for bad_pose in invalid_cases:
            cfg = copy.deepcopy(base)
            cfg['pose_model'] = bad_pose
            with self.assertRaises(ValueError, msg=str(bad_pose)):
                model_config(cfg)

    def test_ablation_configs_diff_and_checkpoint_round_trip(self):
        base_raw = json.loads(BASE_3090_CONFIG.read_text(encoding='utf-8'))
        for name, cfg_path, adaln_cond, pose_self_attn, expected_params in ABLATION_CONFIGS:
            raw = json.loads(cfg_path.read_text(encoding='utf-8'))
            # The ablations share a later, less frequent validation schedule.
            raw_cmp = copy.deepcopy(raw)
            base_cmp = copy.deepcopy(base_raw)
            raw_cmp.pop('pose_model')
            base_cmp.pop('pose_model')
            raw_cmp['training'].pop('output_dir')
            base_cmp['training'].pop('output_dir')
            base_cmp['validation'].update(first_epoch=80, every_epochs=10)
            self.assertEqual(raw_cmp, base_cmp, f'Unexpected config diff in {name}')
            epochs = raw['training']['epochs']
            self.assertEqual([e for e in range(1, epochs + 1) if validation_due(e, epochs, raw['validation'])],
                             list(range(80, 231, 10)))

            cfg = read(cfg_path)
            self.assertEqual(cfg['pose_model']['arch'], 'cross_attn_dit')
            self.assertEqual(cfg['pose_model']['adaln_cond'], adaln_cond)
            self.assertEqual(cfg['pose_model']['pose_self_attn'], pose_self_attn)

            torch.manual_seed(42)
            model = UniAttnModel(cfg)
            self.assertIsInstance(model.pose_flow, CrossAttnPoseFlow)
            self.assertEqual(_param_count(model.pose_flow), expected_params)

            settings = cfg['training']
            opt, sched = optimizer_for(model, settings, settings['warmup_steps'])
            shuffle = torch.Generator().manual_seed(settings['seed'])
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / 'checkpoint_last.pt'
                save_checkpoint(ckpt, model, opt, sched, shuffle, cfg, 'training', 0, 0, float('inf'))
                restored, restored_cfg = load_model(ckpt, torch.device('cpu'), cfg_path.parent)
            self.assertEqual(restored_cfg['pose_model'], cfg['pose_model'])
            torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
