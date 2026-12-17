"""Dream-style pose-only flow: synthetic CPU checks, no optimizer or training run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from b1_uniattn import checkpoint
from b1_uniattn.config import model_config
from b1_uniattn.model import UniAttnModel
from b1_uniattn.model.pose_flow import build_pose_flow
from test_encoder_sharing import ROOT, sample, settings


def config(sa, seed=42, remote=False):
    return settings('d2_dream_pose_sa' if sa else 'd2_dream_pose_nosa', seed, remote)


def flow_inputs():
    return (torch.randn(2, 5, 9), torch.tensor([0.25, 0.75]), torch.randn(2, 5, 128),
            torch.randn(2, 128), torch.randn(2, 5, 9), torch.randn(2, 5, 32, 128))


class DreamPoseTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_configs_are_isolated_and_only_change_the_pose_expert(self):
        outputs = set()
        for seed in (42, 43):
            for remote in (False, True):
                for sa in (False, True):
                    expected = settings('d2_m32', seed, remote)
                    expected['pose_model'].update(arch='dream_pose', pose_self_attn=sa)
                    base = '/root/data-fs/b1-uniattn/runs' if remote else 'H:/code_space/b1-uniattn/runs'
                    variant = 'sa' if sa else 'nosa'
                    dest = f'{base}/d2_dream_pose_{variant}_v1_s{seed}'
                    expected['training']['output_dir'] = dest
                    self.assertEqual(config(sa, seed, remote), expected)
                    outputs.add(dest)
        self.assertEqual(len(outputs), 8)

    def test_invalid_configuration(self):
        for field, value in [('pose_self_attn', 1), ('pose_self_attn', 'false'),
                             ('anchor_memory', False), ('m_proj_mode', 'full'), ('d_model', 127)]:
            cfg = config(False)
            cfg['pose_model'][field] = value
            with self.assertRaises(ValueError):
                model_config(cfg)
        for key in ('pose_self_attn', 'anchor_memory'):
            cfg = config(True)
            del cfg['pose_model'][key]
            with self.assertRaises(ValueError):
                model_config(cfg)
        cfg = config(True)
        cfg['uni_attn']['num_points'] = 31
        with self.assertRaises(ValueError):
            model_config(cfg)

    def test_paired_initialization_and_pose_dependencies(self):
        x, t, *ctx = flow_inputs()
        models = []
        for sa in (False, True):
            torch.manual_seed(42)
            net = UniAttnModel(config(sa)).eval()
            flow = net.pose_flow
            self.assertEqual(flow.attention_mask.shape, (5, 11))
            self.assertTrue(flow.attention_mask[:, :6].all())
            self.assertEqual(flow.attention_mask.sum(1).tolist(), [11 if sa else 7] * 5)
            self.assertNotIn('pose_flow.attention_mask', net.state_dict())
            models.append(net)
        torch.testing.assert_close(models[0].state_dict(), models[1].state_dict(), rtol=0, atol=0)
        for sa, net in enumerate(models):
            # Hold images, time and anatomy fixed. Only perturb L4 in the first item.
            flow = net.pose_flow
            changed = x.clone()
            changed[0, 1] += 1
            with torch.no_grad():
                diff = (flow(changed, t, *ctx) - flow(x, t, *ctx)).abs().amax(dim=2)
            self.assertFalse(diff[1].any())
            self.assertEqual((diff[0] > 0).tolist(), [True]*5 if sa else [False, True, False, False, False])

    @torch.no_grad()
    def test_static_kv_shapes_cache_scope_and_euler(self):
        x, t, m, g, pre, anchors = flow_inputs()
        for sa in (True, False):
            flow = build_pose_flow(**config(sa)['pose_model']).eval()
            cache = flow.prepare_context(m, g, pre, anchors)
            self.assertEqual(len(cache), 4)
            for layer in cache:
                for kv in layer.observation:
                    self.assertEqual(kv.shape, (2, 4, 6, 32))
                for kv in layer.anatomy:
                    self.assertEqual(kv.shape, (10, 4, 33, 32))
            manual = x
            for i in range(4):
                manual = manual + flow(manual, torch.full_like(t, i / 4), m, g, pre, anchors) / 4
            with patch.object(flow, 'prepare_context', wraps=flow.prepare_context) as prepare, \
                    patch.object(flow, '_step', wraps=flow._step) as step:
                cached = flow.integrate(x, m, g, pre, 4, anchors)
                self.assertEqual((prepare.call_count, step.call_count), (1, 4))
                torch.testing.assert_close(cached, manual, rtol=0, atol=0)
                other = flow.integrate(x, m, g, -pre, 4, anchors)
                self.assertEqual(prepare.call_count, 2)
                self.assertFalse(torch.allclose(other, cached))

    @torch.no_grad()
    def test_anatomy_is_local_and_time_modulates_first_attention(self):
        x, t, m, g, pre, anchors = flow_inputs()
        for sa in (True, False):
            flow = build_pose_flow(**config(sa)['pose_model']).eval()
            inputs = []
            handle = flow.pose_blocks[0].pose_kv.register_forward_pre_hook(
                lambda module, args: inputs.append(args[0]))
            try:
                v = flow(x, t, m, g, pre, anchors)
                flow(x, 1-t, m, g, pre, anchors)
                other_pre = pre.clone()
                other_pre[0, 2] += 1
                vp = flow(x, t, m, g, other_pre, anchors)
                other_points = anchors.clone()
                other_points[0, 2].zero_()
                va = flow(x, t, m, g, pre, other_points)
            finally:
                handle.remove()
            self.assertFalse(torch.allclose(inputs[0], inputs[1]))
            for z in inputs[2:]:
                torch.testing.assert_close(z, inputs[0], atol=0, rtol=0)
            for other in (vp, va):
                self.assertFalse(torch.allclose(other[0, 2], v[0, 2]))
                torch.testing.assert_close(other[1], v[1], atol=0, rtol=0)
                if not sa:
                    keep = [0, 1, 3, 4]
                    torch.testing.assert_close(other[:, keep], v[:, keep], atol=0, rtol=0)

    def test_malformed_inputs(self):
        x, t, m, g, pre, anchors = flow_inputs()
        flow = build_pose_flow(**config(False)['pose_model'])
        for i, bad in enumerate((x[:1], t[:, None], m[:, :4], g[:, :4], pre[..., :6], anchors[:, :, :31])):
            args = [x, t, m, g, pre, anchors]
            args[i] = bad
            with self.assertRaises(ValueError):
                flow(*args)
        with self.assertRaises(ValueError):
            flow(x, t, m, g, pre)
        with self.assertRaises(ValueError):
            flow.integrate(x, m, g, pre, 0, anchors)

    def test_end_to_end_loss_gradients_inference_and_checkpoint(self):
        batch = sample()
        noise = torch.randn_like(batch['q_pre'])
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', torch.backends.cuda.matmul.allow_tf32)
        self.addCleanup(setattr, torch.backends.cudnn, 'allow_tf32', torch.backends.cudnn.allow_tf32)
        for sa in (False, True):
            cfg = config(sa)
            # load_model restores the saved runtime. Use the same CPU reduction order on both passes.
            cfg['training']['cpu_threads'] = torch.get_num_threads()
            net = UniAttnModel(cfg).eval()
            with self.assertRaises(ValueError):
                net.initialize_from_d2({})
            terms = net(batch)
            torch.testing.assert_close(terms['loss'], terms['pose_fm'] + .02 * terms['geo'])
            terms['loss'].backward()
            for name, param in net.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            for part in (net.encoder.backbone[0], net.intra_encoder[0], net.pose_flow.pre_pose_proj,
                         net.pose_flow.time_mlp[-1], net.pose_flow.pose_blocks[0].anatomy_kv.kv,
                         net.pose_flow.condition_blocks[0].kv.kv):
                self.assertGreater(part.weight.grad.norm().item(), 0)
            pred = net.predict_pose(batch, 4, noise)
            self.assertTrue(all(torch.isfinite(v).all() for v in pred.values()))
            self.assertEqual(pred['pose_matrices'].shape, (1, 5, 4, 4))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'ema.pt'
                checkpoint.save_ema_checkpoint(path, net.state_dict(), net.config, 'training',
                                               0, 0, float('inf'))
                restored, cfg = checkpoint.load_model(path, torch.device('cpu'), ROOT)
                self.assertIs(cfg['pose_model']['pose_self_attn'], sa)
                torch.testing.assert_close(restored.state_dict(), net.state_dict(), rtol=0, atol=0)
                torch.testing.assert_close(restored.predict_pose(batch, 4, noise), pred, rtol=0, atol=0)
