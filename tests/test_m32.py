"""D2-M32 V1 contracts, using synthetic inputs on CPU."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from b1_uniattn import checkpoint, train
from b1_uniattn.config import model_config, read
from b1_uniattn.model import UniAttnModel
from b1_uniattn.model.local_cross_attention import LocalCrossAttention
from b1_uniattn.model.pose_flow import PoseFlow
from b1_uniattn.pose_codec import encode


ROOT = Path(__file__).resolve().parents[1]


def settings(name='d2_m32', seed=42, suffix=''):
    return read(ROOT / 'configs' / f'v1_fpn_fast_{name}_s{seed}{suffix}.json')


def sample():
    frame = torch.eye(4).expand(1, 5, 4, 4).clone()
    frame[0, :, 2, 3] = torch.arange(-2, 3) * 30.
    q = encode(frame[..., :3, 3] / 30., frame[..., :3, :3])
    return dict(pre_drr_ap=torch.rand(1, 1, 256, 256), intra_drr_ap=torch.rand(1, 1, 256, 256),
                q_pre=q, q_intra=q + .1, frame_pre_lps=frame, object_t_matrix=torch.eye(4).expand_as(frame),
                normalization_scale_mm=torch.tensor([30.]), normalization_origin_mm=torch.zeros(1, 3),
                pre_mass_points=torch.randn(1, 5, 32, 3), pre_mass_weights=torch.rand(1, 5, 32),
                pre_spine_center=torch.zeros(1, 3))


class M32Test(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_config_only_changes_memory_and_destination(self):
        for seed in (42, 43):
            for suffix in ('', '_3090'):
                expected = settings('d2', seed, suffix)
                expected['pose_model']['anchor_memory'] = True
                root = '/root/data-fs/b1-uniattn/runs' if suffix else 'H:/code_space/b1-uniattn/runs'
                expected['training']['output_dir'] = f'{root}/d2_m32_v1_s{seed}'
                self.assertEqual(settings('d2_m32', seed, suffix), expected)
        for section, key, value in [('pose_model', 'anchor_memory', 1), ('pose_model', 'anchor_memory', 'true'),
                                    ('uni_attn', 'num_points', 16), ('uni_attn', 'dim', 64),
                                    ('uni_attn', 'out_dim', 64)]:
            cfg = settings()
            cfg[section][key] = value
            with self.assertRaises(ValueError):
                model_config(cfg)

    @torch.no_grad()
    def test_paired_initialization_loss_and_four_steps(self):
        batch = sample()
        noise = torch.randn_like(batch['q_pre'])
        for seed in (42, 43):
            torch.manual_seed(seed)
            base = UniAttnModel(settings('d2', seed)).eval()
            rng = torch.get_rng_state()
            torch.manual_seed(seed)
            net = UniAttnModel(settings('d2_m32', seed)).eval()
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in net.parameters()), 6_417_931)
            self.assertEqual(sum(p.numel() for p in net.pose_flow.local_blocks.parameters()), 262_656)
            state = net.state_dict()
            for key, value in base.state_dict().items():
                self.assertTrue(torch.equal(state[key], value), key)
            m, g, anchors = net.encode(batch)
            self.assertEqual(anchors.shape, (1, 5, 32, 128))
            torch.testing.assert_close((m, g), base.encode(batch), rtol=0, atol=0)
            torch.testing.assert_close(net.predict_pose(batch, 4, noise), base.predict_pose(batch, 4, noise),
                                       rtol=0, atol=0)
            torch.manual_seed(seed)
            terms = net(batch)
            torch.manual_seed(seed)
            torch.testing.assert_close(terms, base(batch), rtol=0, atol=0)

    def test_zero_start_then_gradient_to_anchors_and_encoders(self):
        net = UniAttnModel(settings())
        blocks = net.pose_flow.local_blocks
        self.assertEqual(len({b.q_proj.weight.data_ptr() for b in blocks}), 4)
        batch = sample()
        net(batch)['loss'].backward()
        for block in blocks:
            self.assertGreater(block.out_proj.weight.grad.norm().item(), 0)
            for proj in (block.q_proj, block.k_proj, block.v_proj):
                self.assertEqual(proj.weight.grad.norm().item(), 0)
        # One synthetic update of the new projections, with no dataset or training run.
        optimizer = torch.optim.AdamW(blocks.parameters(), lr=1e-4, weight_decay=0)
        optimizer.step()
        net.zero_grad(set_to_none=True)
        m, g, memory = net.encode(batch)
        self.assertTrue(memory.requires_grad)
        memory.retain_grad()
        # Isolate the local route by disconnecting both original readouts.
        velocity = net.pose_flow(torch.randn_like(batch['q_pre']), torch.tensor([.25]),
                                 m.detach(), g.detach(), batch['q_pre'], memory)
        velocity.square().mean().backward()
        probes = [memory, net.condition.blocks[-1].qkv.weight, net.encoder.backbone[0].weight,
                  net.intra_encoder[0].weight]
        for tensor in [*probes, *blocks.parameters()]:
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.norm().item(), 0)

    @torch.no_grad()
    def test_isolation_permutation_and_query_dependence(self):
        block = LocalCrossAttention(128, 4)
        torch.nn.init.eye_(block.out_proj.weight)
        h, pose = torch.randn(2, 5, 32, 128), torch.randn(2, 5, 128)
        result = block(pose, block.project_memory(h))
        permuted = block(pose, block.project_memory(h[:, :, torch.randperm(32)]))
        torch.testing.assert_close(result, permuted)
        self.assertFalse(torch.allclose(result, block(-pose, block.project_memory(h))))
        h[0, 2].zero_()
        changed = block(pose, block.project_memory(h))
        expected = result.clone()
        expected[0, 2].zero_()
        torch.testing.assert_close(changed, expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_cache_only_within_one_integration(self):
        flow = PoseFlow(**settings()['pose_model'])
        for block in flow.local_blocks:
            torch.nn.init.eye_(block.out_proj.weight)
        x, pre = torch.randn(2, 2, 5, 9)
        m, g, h = torch.randn(2, 5, 128), torch.randn(2, 128), torch.randn(2, 5, 32, 128)
        with self.assertRaises(ValueError):
            flow(x, torch.zeros(2), m, g, pre)
        with self.assertRaises(ValueError):
            flow.integrate(x, m, g, pre, 4, h[:, :, :31])
        manual = x
        for step in range(4):
            manual = manual + flow(manual, torch.full((2,), step / 4), m, g, pre, h) / 4
        layer = flow.local_blocks[0]
        with patch.object(layer, 'project_memory', wraps=layer.project_memory) as kv, \
                patch.object(layer, 'forward', wraps=layer.forward) as query:
            cached = flow.integrate(x, m, g, pre, 4, h)
            self.assertEqual((kv.call_count, query.call_count), (1, 4))
            torch.testing.assert_close(cached, manual, rtol=0, atol=0)
            other = flow.integrate(x, m, g, pre, 4, -h)
            self.assertEqual(kv.call_count, 2)
            self.assertFalse(torch.allclose(cached, other))

    def test_d2_import_and_strict_m32_checkpoint(self):
        base, net = UniAttnModel(settings('d2')), UniAttnModel(settings())
        state = base.state_dict()
        net.initialize_from_d2(state)
        self.assertTrue(torch.equal(net.encoder.lat1[0].weight, base.encoder.lat1[0].weight))
        with self.assertRaises(ValueError):
            net.initialize_from_d2(net.state_dict())
        del state['pose_flow.velocity_out.weight']
        with self.assertRaises(RuntimeError):
            net.initialize_from_d2(state)
        with torch.no_grad():
            net.pose_flow.local_blocks[0].out_proj.weight.fill_(.01)
        ema = train.init_ema(net)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'ema.pt'
            checkpoint.save_ema_checkpoint(path, ema, net.config, 'training', 1, 1, float('inf'))
            restored, cfg = checkpoint.load_model(path, torch.device('cpu'), ROOT)
            self.assertTrue(cfg['pose_model']['anchor_memory'])
            torch.testing.assert_close(restored.state_dict(), net.state_dict(), rtol=0, atol=0)
