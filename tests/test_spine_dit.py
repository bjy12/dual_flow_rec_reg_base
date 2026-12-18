"""SpineDiT contracts on CPU. Staged gradient checks use manual perturbations only."""
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from b1_uniattn import checkpoint, train
from b1_uniattn.config import model_config, runtime
from b1_uniattn.diagnose_spine_dit import diagnose, probe_batch
from b1_uniattn.model import UniAttnModel
from b1_uniattn.model.pose_flow import build_pose_flow
from b1_uniattn.model.spine_dit import decouple_pre
from test_encoder_sharing import ROOT, sample, settings


def config(i, seed=42, remote=False):
    return settings(f'd2_spine_dit_s{i}', seed, remote)


def expert(i):
    return build_pose_flow(**config(i)['pose_model']).eval()


def inputs():
    return (torch.randn(2, 5, 9), torch.tensor([0.25, 0.75]), torch.randn(2, 5, 128),
            torch.randn(2, 128), sample()['q_pre'].repeat(2, 1, 1), torch.randn(2, 5, 32, 128))


@torch.no_grad()
def open_paths(flow, local=True):
    # Avoid vacuous equality checks through either a zero output or zero block gates.
    flow.velocity_out.weight.normal_(std=.03)
    for block in flow.pose_blocks:
        block.adaln[-1].bias.view(6, -1)[2::3].fill_(.25)
        if local and block.local is not None:
            block.local.adaln.mlp[-1].bias.view(3, -1)[2].fill_(.25)


class SpineDiTTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        torch.manual_seed(42)

    def test_twelve_configs_only_change_expert_and_destination(self):
        for seed in (42, 43):
            for remote in (False, True):
                for i in (1, 2, 3):
                    expected = settings('d2', seed, remote)
                    expected['pose_model'].update(arch='spine_dit', centered_skip=i >= 2, anchor_memory=i == 3)
                    base = '/root/data-fs/b1-uniattn/runs' if remote else 'H:/code_space/b1-uniattn/runs'
                    expected['training']['output_dir'] = f'{base}/d2_spine_dit_s{i}_v1_s{seed}'
                    self.assertEqual(config(i, seed, remote), expected)

    def test_invalid_settings_and_delta_forwarding(self):
        for section, field, value in [
            ('pose_model', 'anchor_memory', 1), ('pose_model', 'centered_skip', 'false'),
            ('pose_model', 'centered_skip', False), ('pose_model', 'pointnet', True),
            ('pose_model', 'pose_self_attn', True), ('pose_model', 'd_model', 127),
            ('uni_attn', 'num_points', 31), ('uni_attn', 'dim', 64)
        ]:
            cfg = config(3)
            cfg[section][field] = value
            with self.assertRaises(ValueError):
                model_config(cfg)
        for key in ('centered_skip', 'anchor_memory'):
            cfg = config(1)
            del cfg['pose_model'][key]
            with self.assertRaises(ValueError):
                model_config(cfg)
        cfg = config(2)
        cfg['uni_attn']['out_dim'] = 64
        with self.assertRaises(ValueError):
            model_config(cfg)
        cfg = config(1)
        cfg['data']['delta'] = .4
        saved = deepcopy(cfg)
        self.assertEqual(UniAttnModel(cfg).pose_flow.delta, .4)
        self.assertEqual(saved, cfg)
        for delta in (0, float('nan'), True):
            with self.assertRaises(ValueError):
                build_pose_flow(**cfg['pose_model'], delta=delta)

    @torch.no_grad()
    def test_shared_initialization_and_counts(self):
        for seed in (42, 43):
            torch.manual_seed(seed)
            base = UniAttnModel(settings('d2', seed)).state_dict()
            for i, count in enumerate((5848331, 5850260, 6311572), 1):
                torch.manual_seed(seed)
                net = UniAttnModel(config(i, seed))
                self.assertEqual(sum(p.numel() for p in net.parameters()), count)
                state = net.state_dict()
                for k, v in base.items():
                    if not k.startswith('pose_flow.'):
                        self.assertTrue(torch.equal(v, state[k]), k)
                if i == 1:
                    s1 = net.pose_flow.state_dict()
                elif i == 2:
                    s2 = net.pose_flow.state_dict()
                    for k, v in s1.items():
                        if not k.startswith(('pose_in.', 'velocity_out.')):
                            self.assertTrue(torch.equal(v, s2[k]), k)
                    rng = torch.get_rng_state()
                else:
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                    shared = {k: v for k, v in net.pose_flow.state_dict().items() if '.local.' not in k}
                    torch.testing.assert_close(shared, s2, rtol=0, atol=0)

    @torch.no_grad()
    def test_s3_closed_equals_nontrivial_s2(self):
        x, t, m, g, q, anchors = inputs()
        torch.manual_seed(42)
        s2 = expert(2)
        torch.manual_seed(42)
        s3 = expert(3)
        for flow in (s2, s3):
            torch.manual_seed(133)
            open_paths(flow, local=False)
        self.assertTrue(torch.equal(s2(x, t, m, g, q), s3(x, t, m, g, q, anchors)))
        self.assertTrue(torch.equal(s2.integrate(x, m, g, q, 4), s3.integrate(x, m, g, q, 4, anchors)))

    @torch.no_grad()
    def test_centered_initial_endpoint_and_relative_geometry(self):
        x, t, m, g, q, anchors = inputs()
        phi = decouple_pre(q, .2)
        torch.testing.assert_close(phi[..., :3].mean(1), torch.zeros(2, 3))
        torch.testing.assert_close(phi[..., 3:].unflatten(-1, (2, 3)).norm(dim=-1), torch.ones(2, 5, 2))
        for i in (2, 3):
            flow = expert(i)
            memory = anchors if i == 3 else None
            for radius in (0, 1, 3, 6, 10):
                noise = radius * torch.nn.functional.normalize(x, dim=-1)
                endpoint = flow.integrate(noise, m, g, q, 1, memory)
                torch.testing.assert_close(endpoint, q, atol=1e-6, rtol=0)
            velocity = flow(x, t, m, g, q, memory)
            self.assertTrue(torch.equal(velocity, q - (x - t[:, None, None] * q)))

    @torch.no_grad()
    def test_common_translation_equivariance_with_open_gates(self):
        x, t, m, g, q, anchors = inputs()
        for i in (2, 3):
            flow = expert(i)
            open_paths(flow)
            flow.skip_head[-1].weight.normal_(std=.02)
            memory = anchors if i == 3 else None
            for axis in range(3):
                d = torch.zeros_like(q)
                d[..., axis::3] = torch.tensor([1., -1.])[:, None, None] / 30
                for time in (t, torch.zeros_like(t), torch.ones_like(t)):
                    v = flow(x, time, m, g, q, memory)
                    shifted = flow(x + time[:, None, None] * d, time, m, g, q + d, memory)
                    torch.testing.assert_close(shifted - v, d, atol=3e-6, rtol=0)
                base = flow.integrate(x, m, g, q, 4, memory)
                shift = flow.integrate(x, m, g, q + d, 4, memory)
                torch.testing.assert_close(shift - base, d, atol=3e-6, rtol=0)

    @torch.no_grad()
    def test_no_dynamic_cross_talk_and_locality(self):
        x, t, m, g, q, anchors = inputs()
        for i in (1, 2, 3):
            flow = expert(i)
            open_paths(flow)
            memory = anchors if i == 3 else None
            v = flow(x, t, m, g, q, memory)
            for source in ([x, memory] if i == 3 else [x]):
                alt = source.clone()
                alt[0, 1] += 1
                changed = flow(alt if source is x else x, t, m, g, q, memory if source is x else alt)
                mask = (changed != v).any(-1)
                self.assertEqual(mask.nonzero().tolist(), [[0, 1]])

    @torch.no_grad()
    def test_cache_and_shapes(self):
        x, t, m, g, q, anchors = inputs()
        for i in (1, 2, 3):
            flow = expert(i)
            open_paths(flow)
            memory = anchors if i == 3 else None
            cache = flow.prepare_context(m, g, q, memory)
            self.assertEqual(cache.static_cond.shape, (2, 5, 128))
            for layer in cache.layers:
                self.assertEqual(layer.observation.key.shape, (2, 4, 6, 32))
                if i == 3:
                    self.assertEqual(layer.anchors.value.shape, (10, 4, 32, 32))
                else:
                    self.assertIsNone(layer.anchors)
            manual = x
            for j in range(4):
                manual = manual + flow(manual, torch.full_like(t, j/4), m, g, q, memory)/4
            with patch.object(flow, 'prepare_context', wraps=flow.prepare_context) as prepare, \
                    patch.object(flow, '_step', wraps=flow._step) as step:
                self.assertTrue(torch.equal(flow.integrate(x, m, g, q, 4, memory), manual))
                self.assertEqual((prepare.call_count, step.call_count), (1, 4))
            for steps in (0, -1, True, 1.2):
                with self.assertRaises(ValueError):
                    flow.integrate(x, m, g, q, steps, memory)
            for j in range(6):
                args = [x, t, m, g, q, memory]
                if j == 5:
                    args[j] = None if i == 3 else anchors
                else:
                    args[j] = args[j][:1]
                with self.assertRaises(ValueError):
                    flow(*args)
            if i == 3:
                with self.assertRaises(ValueError):
                    flow(x, t, m, g, q, anchors[:, :, :-1])

    def test_staged_gradients(self):
        batch = sample()
        for i in (1, 2, 3):
            net = UniAttnModel(config(i))
            flow = net.pose_flow
            terms = net(batch)
            self.assertTrue(torch.isfinite(terms['loss']))
            terms['loss'].backward()
            for name, p in net.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(flow.velocity_out.weight.grad.norm(), 0)
            self.assertTrue(all(not p.grad.any() for p in net.condition.parameters()))
            if i >= 2:
                self.assertGreater(flow.skip_head[-1].weight.grad.norm(), 0)
                self.assertFalse(flow.pose_blocks[0].adaln[-1].weight.grad.any())
                with torch.no_grad():
                    flow.velocity_out.weight.normal_(std=.03)
                net.zero_grad(set_to_none=True)
                net(batch)['loss'].backward()
            for block in flow.pose_blocks:
                gates = block.adaln[-1].weight.grad.view(6, -1)[2::3]
                self.assertTrue((gates.norm(dim=1) > 0).all())
                if i == 3:
                    self.assertGreater(block.local.adaln.mlp[-1].weight.grad[256:].norm(), 0)
            open_paths(flow)
            net.zero_grad(set_to_none=True)
            net(batch)['loss'].backward()
            modules = [net.encoder, net.intra_encoder, net.condition, flow.cond_g_proj,
                       flow.cond_m_proj, flow.context_blocks]
            if i == 3:
                modules.extend(block.local.kv for block in flow.pose_blocks)
            for module in modules:
                total = sum(p.grad.abs().sum() for p in module.parameters())
                self.assertTrue(torch.isfinite(total) and total > 0)

    @torch.no_grad()
    def test_anchor_interventions_and_gate_statistics(self):
        x, _, m, g, q, anchors = inputs()
        flow = expert(3)
        open_paths(flow)
        original = flow.integrate(x, m, g, q, 4, anchors)
        outputs, stats = probe_batch(flow, x, q, (m, g, anchors))
        self.assertTrue(torch.equal(outputs['full'], original))
        self.assertEqual(len(outputs), 8)
        self.assertEqual(stats['gate_abs'].shape, (2, 4, 4))
        self.assertTrue((stats['gate_abs'] == .25).all())
        self.assertTrue((stats['update_l2'] > 0).all())
        for name, pose in outputs.items():
            if name != 'full':
                self.assertFalse(torch.equal(pose, original), name)
        self.assertTrue(torch.equal(flow.integrate(x, m, g, q, 4, anchors), original))
        # A zero memory gives a zero readout because the value and output maps have no bias.
        self.assertTrue(torch.equal(outputs['off_all'], flow.integrate(x, m, g, q, 4, anchors * 0)))
        for name, disabled in [('off_early', (0, 1)), ('off_late', (2, 3))]:
            state = x
            for step in range(4):
                mem = anchors * 0 if step in disabled else anchors
                state = state + flow(state, x.new_full((2,), step / 4), m, g, q, mem) / 4
            self.assertTrue(torch.equal(outputs[name], state))

    @torch.no_grad()
    def test_paired_swap_report(self):
        class Cases(list):
            evaluation = True
            records = [dict(case_uid=key) for key in ('A', 'B', 'A')]

        cases = Cases()
        for j in range(3):
            row = {k: v[0] for k, v in sample().items()}
            row.update(points_xyz_mm=torch.randn(5, 128, 3), frame_intra_lps=row['frame_pre_lps'],
                       dataset_index=j, sample_uid=str(j))
            cases.append(row)
        for i in (1, 2, 3):
            net = UniAttnModel(config(i)).eval()
            open_paths(net.pose_flow)
            result = diagnose(net, cases, torch.device('cpu'), 2, swap=True)
            self.assertEqual(result['summary']['full']['count'], 3)
            self.assertEqual(result['summary']['full']['delta_vs_full']['tre_mm']['mean'], 0.)
            self.assertEqual([c['donor_index'] for c in result['cases']['swap_m_g']], [2, 0])
            self.assertEqual('swap_anchors' in result['cases'], i == 3)
            self.assertEqual('swap_both' in result['cases'], i == 3)
            self.assertEqual('gate_abs' in result['mean_by_step_layer'], i == 3)

    @torch.no_grad()
    def test_snapshot_and_ema_round_trip(self):
        batch = sample()
        noise = torch.randn_like(batch['q_pre'])
        for i in (1, 2, 3):
            net = UniAttnModel(config(i)).eval()
            open_paths(net.pose_flow)
            runtime(net.config)
            expected = net.predict_pose(batch, 4, noise)
            with tempfile.TemporaryDirectory() as folder:
                raw, ema = Path(folder)/'raw.pt', Path(folder)/'ema.pt'
                checkpoint.save_snapshot(raw, net, net.config, 1, 1)
                checkpoint.save_ema_checkpoint(ema, train.init_ema(net), net.config, 'training', 1, 1, float('inf'))
                for path in (raw, ema):
                    restored, cfg = checkpoint.load_model(path, torch.device('cpu'), ROOT)
                    self.assertEqual(cfg['pose_model'], net.config['pose_model'])
                    torch.testing.assert_close(restored.state_dict(), net.state_dict(), rtol=0, atol=0)
                    torch.testing.assert_close(restored.predict_pose(batch, 4, noise), expected, rtol=0, atol=0)
