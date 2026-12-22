import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from b1_uniattn.config import model_config
from b1_uniattn.model.condition import UniAttnCondition
from b1_uniattn.model.position import rotate
from test_encoder_sharing import make_model, settings


MODES = {'q1': 'split_three', 'q2': 'anchor_image'}


class SplitQKVTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_configs(self):
        for variant, mode in MODES.items():
            for remote in (False, True):
                expected = settings('d2_afh', remote=remote)
                expected['uni_attn']['qkv_mode'] = mode
                root = expected['training']['output_dir'].rsplit('/', 1)[0]
                expected['training']['output_dir'] = f'{root}/d2_afh_{variant}_s42'
                self.assertEqual(settings(f'd2_afh_{variant}', remote=remote), expected)
        cfg = settings('d2_afh')
        self.assertNotIn('qkv_mode', model_config(cfg)['uni_attn'])
        for invalid in (False, None, 'split', [], 1):
            cfg['uni_attn']['qkv_mode'] = invalid
            with self.assertRaisesRegex(ValueError, 'qkv_mode'):
                model_config(cfg)

    def test_shared_default(self):
        cfg = settings('d2_afh')['uni_attn']
        legacy = UniAttnCondition(**cfg)
        explicit = UniAttnCondition(**cfg, qkv_mode='shared')
        explicit.load_state_dict(legacy.state_dict(), strict=True)
        x = torch.randn(2, 13, 128)
        block = explicit.blocks[0]
        self.assertTrue(torch.equal(block.project_qkv(x), block.qkv(x)))

    def test_pairing_counts_and_strict_roundtrip(self):
        base = make_model('d2_afh')
        rng = torch.get_rng_state()
        count = sum(p.numel() for p in base.parameters())
        paired = []
        for variant, extra in [('q1', 594432), ('q2', 297216)]:
            name = f'd2_afh_{variant}'
            net = make_model(name)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in net.parameters()) - count, extra)
            state = net.state_dict()
            for key, value in base.state_dict().items():
                self.assertTrue(torch.equal(value, state[key]), key)
            self.assertEqual(len(net.condition.blocks), 6)
            seen = []
            for i, block in enumerate(net.condition.blocks):
                if variant == 'q1':
                    paired.append(block.qkv_intra.weight)
                    added = [block.qkv_intra, block.qkv_pre]
                else:
                    self.assertTrue(torch.equal(paired[i], block.qkv_image.weight))
                    added = [block.qkv_image]
                for layer in added:
                    self.assertFalse(torch.equal(layer.weight, block.qkv.weight))
                    self.assertFalse(any(torch.equal(layer.weight, w) for w in seen))
                    seen.append(layer.weight)
                    self.assertEqual(torch.count_nonzero(layer.bias).item(), 0)
            restored = make_model(name)
            with torch.no_grad():
                for param in restored.parameters():
                    param.zero_()
            restored.load_state_dict(state, strict=True)
            for key, value in restored.state_dict().items():
                self.assertTrue(torch.equal(value, state[key]), key)
            with self.assertRaises(RuntimeError):
                restored.load_state_dict(base.state_dict(), strict=True)

    def test_dynamic_routing_joint_attention_and_gradients(self):
        for mode in MODES.values():
            cfg = settings('d2_afh')['uni_attn']
            cfg.update(qkv_mode=mode, num_points=2, grid=12)
            c = UniAttnCondition(**cfg)
            # Ten anchors followed by two 3x3 grids.
            mask = torch.ones(28, 28, dtype=torch.bool)
            mask[:10, 19:] = False
            self.assertTrue(torch.equal(c.attn_mask, mask))
            phases = c.rope(torch.randn(2, 28, 3))
            x = torch.randn(2, 28, 128)
            for block in c.blocks:
                if mode == 'split_three':
                    layers = [block.qkv, block.qkv_intra, block.qkv_pre]
                    sizes = [10, 9, 9]
                else:
                    layers = [block.qkv, block.qkv_image]
                    sizes = [10, 18]
                with torch.no_grad():
                    parts = block.norm1(x).split(sizes, dim=1)
                    packed = torch.cat([layer(t) for layer, t in zip(layers, parts)], 1)
                    q, k, v = packed.reshape(2, 28, 3, 4, 32).permute(2, 0, 3, 1, 4)
                with patch.object(F, 'scaled_dot_product_attention',
                                  wraps=F.scaled_dot_product_attention) as sdpa:
                    x = block(x, phases, c.attn_mask)
                sdpa.assert_called_once()
                self.assertIs(sdpa.call_args.kwargs['attn_mask'], c.attn_mask)
                torch.testing.assert_close(sdpa.call_args.args, (rotate(q, phases), rotate(k, phases), v))
            x.square().mean().backward()
            for name, param in c.blocks.named_parameters():
                if 'qkv' in name:
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                    self.assertGreater(param.grad.norm().item(), 0, name)
