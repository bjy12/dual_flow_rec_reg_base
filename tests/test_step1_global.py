"""G1/G2/G3 paired ablations with synthetic CPU inputs."""
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

from b1_uniattn.config import model_config
from b1_uniattn.model import UniAttnModel
from test_encoder_sharing import make_model, sample, settings


G1, G2, G3 = 'd2_g1_clean', 'd2_g2_gated_m32', 'd2_g3_shared_aux'


class Step1GlobalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_config_isolation(self):
        for seed in (42, 43):
            for remote in (False, True):
                root = '/root/data-fs/b1-uniattn/runs' if remote else 'H:/code_space/b1-uniattn/runs'
                for variant in (G1, G2, G3):
                    cfg = settings('d2_mproj_off', seed, remote)
                    cfg['training']['output_dir'] = f'{root}/{variant}_v1_s{seed}'
                    cfg['uni_attn'].update(anchor_feature_head=True, m_pool_heads=4)
                    if variant == G2:
                        cfg['pose_model'].update(anchor_memory=True, local_mode='gated')
                    if variant == G3:
                        cfg['shared_aux'] = {'hidden_dim': 256}
                        cfg['loss_weights']['shared_aux'] = 1.0
                    self.assertEqual(settings(variant, seed, remote), cfg)

    def test_invalid_options(self):
        for variant, section, key, values in (
            (G1, 'pose_model', 'local_mode', ['gated', 'plain']),
            (G2, 'pose_model', 'local_mode', [None, 'unknown']),
            (G2, 'uni_attn', 'num_points', [31]),
            (G1, 'loss_weights', 'shared_aux', [1.0]),
            (G3, 'loss_weights', 'shared_aux', [True, 0, -1, float('nan'), float('inf')]),
            (G3, 'shared_aux', 'hidden_dim', [0, -1, 1.5, True]),
            (G3, 'uni_attn', 'out_dim', [64]),
            (G3, 'validation', 'log_steps', [[0, 4]]),
        ):
            for value in values:
                cfg = settings(variant)
                cfg[section][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    model_config(cfg)
        missing, both, direct = settings(G3), settings(G3), settings('r0', remote=True)
        del missing['loss_weights']['shared_aux']
        both['aux_head'] = {'hidden_dim': 256}
        both['loss_weights']['aux'] = 1
        direct['shared_aux'] = {'hidden_dim': 256}
        for cfg in (missing, both, direct):
            with self.assertRaises(ValueError):
                model_config(cfg)

    @torch.no_grad()
    def test_paired_initialization_and_predictions(self):
        batch = sample()
        noise = torch.randn_like(batch['q_pre'])
        for seed in (42, 43):
            base = make_model(G1, seed)
            rng = torch.get_rng_state()
            self.assertEqual(sum(p.numel() for p in base.parameters()), 6_450_830)
            expected = base.predict_pose(batch, 4, noise)
            terms = base(batch)
            for variant, size in ((G2, 7_108_750), (G3, 6_616_977)):
                net = make_model(variant, seed)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(sum(p.numel() for p in net.parameters()), size)
                state = net.state_dict()
                for key, value in base.state_dict().items():
                    self.assertTrue(torch.equal(value, state[key]), key)
                torch.testing.assert_close(net.predict_pose(batch, 4, noise), expected, atol=0, rtol=0)
                actual = net(batch)
                for key in ('pose_fm', 'geo', 'degenerate_fraction'):
                    self.assertTrue(torch.equal(terms[key], actual[key]), key)
                if variant == G2:
                    torch.testing.assert_close(actual, terms, atol=0, rtol=0)
                else:
                    self.assertTrue(torch.equal(terms['loss'] + actual['shared_aux'], actual['loss']))
                UniAttnModel(settings(variant, seed)).load_state_dict(state, strict=True)

    def test_gate_unlocks_all_layers(self):
        net = make_model(G2).train()
        blocks = net.pose_flow.local_blocks
        batch = sample()
        net(batch)['loss'].backward()
        for block in blocks:
            linear = block.adaln_mlp[-1]
            self.assertGreater(linear.weight.grad[256:].norm().item(), 0)
            self.assertEqual(linear.weight.grad[:256].norm().item(), 0)
            self.assertEqual(block.out_proj.weight.grad.norm().item(), 0)
        torch.optim.SGD(blocks.parameters(), lr=.01).step()
        net.zero_grad(set_to_none=True)
        net(batch)['loss'].backward()
        for block in blocks:
            for proj in (block.q_proj, block.k_proj, block.v_proj, block.out_proj):
                self.assertGreater(proj.weight.grad.norm().item(), 0)

    @torch.no_grad()
    def test_local_condition_isolation_and_cache(self):
        flow = make_model(G2).pose_flow
        x, pre = torch.randn(2, 2, 5, 9)
        m, g = torch.randn(2, 5, 128), torch.randn(2, 128)
        anchors = torch.randn(2, 5, 32, 128)
        for block in flow.local_blocks:
            block.adaln_mlp[-1].bias[256:].fill_(1.)
        manual = x
        for step in range(4):
            manual = manual + flow(manual, torch.full((2,), step / 4), m, g, pre, anchors) / 4
        with ExitStack() as stack:
            projections = [stack.enter_context(patch.object(b, 'project_memory', wraps=b.project_memory))
                           for b in flow.local_blocks]
            layer = flow.local_blocks[0]
            query = stack.enter_context(patch.object(layer, 'forward', wraps=layer.forward))
            cached = flow.integrate(x, m, g, pre, 4, anchors)
            torch.testing.assert_close(cached, manual, atol=0, rtol=0)
            self.assertEqual([kv.call_count for kv in projections], [1] * 4)
            self.assertEqual(query.call_count, 4)
            for step, call in enumerate(query.call_args_list):
                time = flow.time_embedding(torch.full((2,), step / 4))[:, None].expand_as(m)
                self.assertTrue(torch.equal(call.args[2], torch.cat((time, m), -1)))
            pose, kv, cond = query.call_args.args
        expected = layer(pose, kv, cond)
        anchors[0, 2].zero_()
        actual = layer(pose, layer.project_memory(anchors), cond)
        self.assertGreater(expected[0, 2].norm().item(), 0)
        expected[0, 2].zero_()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_shared_target_units_and_gradient_isolation(self):
        net = make_model(G3).train()
        batch = sample()
        batch['q_intra'][0, 0, :3] += torch.tensor([.1, -.2, .3])
        target = (batch['q_intra'][..., :3] - batch['q_pre'][..., :3]).mean(1)
        terms = net(batch)
        torch.testing.assert_close(terms['shared_aux'], target.square().mean())
        torch.testing.assert_close(terms['shared_aux_mm'], target.norm() * 30)
        torch.testing.assert_close(terms['shared_aux_p_mm'], target[0, 1].abs() * 30)
        terms['shared_aux'].backward()
        self.assertGreater(net.shared_aux_head[-1].weight.grad.norm().item(), 0)
        self.assertEqual(net.condition.m_out_proj.weight.grad.norm().item(), 0)
        torch.optim.SGD(net.shared_aux_head.parameters(), lr=.01).step()
        net.zero_grad(set_to_none=True)
        net(batch)['shared_aux'].backward()
        self.assertIsNone(net.condition.g_out_proj.weight.grad)
        self.assertTrue(all(p.grad is None for p in net.pose_flow.parameters()))
        for module in (net.condition.m_out_proj, net.condition.anchor_feature_head.net[0],
                       net.encoder.backbone[0], net.intra_encoder[0]):
            self.assertGreater(module.weight.grad.norm().item(), 0)

    @torch.no_grad()
    def test_depth_fusion_only_translates_p(self):
        net = make_model(G3)
        batch = {k: torch.cat((v, v)) for k, v in sample().items()}
        batch['normalization_scale_mm'][1] = 45.
        net.shared_aux_head[-1].bias.fill_(.25)
        noise = torch.randn_like(batch['q_pre'])
        with patch.object(net.shared_aux_head, 'forward', wraps=net.shared_aux_head.forward) as aux:
            original = net.predict_pose(batch, 4, noise)
            aux.assert_not_called()
        flow_p = (original['q_intra'][..., 1] - batch['q_pre'][..., 1]).mean(1)
        for alpha in (.5, 1.):
            fused = net.predict_pose(batch, 4, noise, shared_depth_alpha=alpha)
            shift = alpha * (.25 - flow_p)
            expected = {k: v.clone() for k, v in original.items()}
            expected['q_intra'][..., 1::3] += shift[:, None, None]
            for key in ('frame_intra_lps', 'pose_matrices'):
                expected[key][..., 1, 3] += (shift * batch['normalization_scale_mm'])[:, None]
            torch.testing.assert_close(fused, expected, atol=0, rtol=0)
        for value in (-.1, 1.1, float('nan'), True):
            with self.assertRaises(ValueError):
                net.predict_pose(batch, shared_depth_alpha=value)
        with self.assertRaises(ValueError):
            make_model(G1).predict_pose(batch, shared_depth_alpha=.5)
