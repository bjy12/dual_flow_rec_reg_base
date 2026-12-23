from pathlib import Path
import tempfile
import unittest

import torch

from b1_uniattn.checkpoint import load_model
from b1_uniattn.config import model_config
from b1_uniattn.model import UniAttnModel
from test_encoder_sharing import sample, settings


class PointRayExpertTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.shared_cfg = settings('d2_afh_m3_point_ray')
        self.cfg = settings('d2_afh_m3_point_ray_dual')
        torch.manual_seed(42)
        self.shared = UniAttnModel(self.shared_cfg).eval()
        torch.manual_seed(42)
        self.dual = UniAttnModel(self.cfg).eval()
        self.batch = sample()

    @torch.no_grad()
    def test_paired_initialization_and_checkpoint(self):
        for block in self.dual.condition.blocks:
            for name, copy in block.image_expert.named_parameters():
                original = block.get_parameter(name)
                self.assertNotEqual(original.data_ptr(), copy.data_ptr())
                torch.testing.assert_close(original, copy, atol=0, rtol=0)

        def trace(model):
            layers = []
            hooks = [b.register_forward_hook(lambda m, args, out: layers.append(out))
                     for b in model.condition.blocks]
            try:
                m, g = model.encode(self.batch)
            finally:
                for h in hooks:
                    h.remove()
            prediction = model.predict_pose(self.batch, noise=torch.zeros_like(self.batch['q_pre']))
            return [*layers, m, g, prediction['q_intra']]

        reference = trace(self.shared)
        for old, new in zip(reference, trace(self.dual)):
            torch.testing.assert_close(old, new, atol=2e-5, rtol=2e-5)
        # Perturb only the first image FFN, then check the exact layer where A can change.
        self.dual.condition.blocks[0].image_expert.mlp[-1].bias[0] += 1
        changed = trace(self.dual)
        a = self.dual.condition.blocks[0].anchor_count
        torch.testing.assert_close(reference[0][:, :a], changed[0][:, :a], atol=2e-5, rtol=2e-5)
        self.assertFalse(torch.allclose(reference[0][:, a:], changed[0][:, a:]))
        self.assertFalse(torch.allclose(reference[1][:, :a], changed[1][:, :a]))
        for cfg, model in [(self.shared_cfg, self.shared), (self.cfg, self.dual)]:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'model.pt'
                torch.save(dict(config=cfg, model_state=model.state_dict()), path)
                restored, _ = load_model(path, 'cpu', Path(folder))
                torch.testing.assert_close(trace(model)[-1], trace(restored)[-1])

    def test_cross_expert_gradients(self):
        rows = []
        block = self.dual.condition.blocks[0]
        hook = block.register_forward_hook(lambda m, args, out: rows.append(out))
        try:
            loss = self.dual(self.batch)['loss']
        finally:
            hook.remove()
        a = block.anchor_count
        i = a + (rows[0].size(1) - a) // 2
        for row, weight, visible in [(slice(0, a), block.image_expert.qkv.weight, True),
                                     (slice(a, i), block.qkv.weight, True),
                                     (slice(i, None), block.qkv.weight, False)]:
            grad, = torch.autograd.grad(rows[0][:, row, 0].sum(), weight, retain_graph=True)
            for kv_grad in grad.chunk(3)[1:]:
                self.assertEqual(kv_grad.abs().max().item() > 0, visible)
        loss.backward()
        for expert in (block, block.image_expert):
            self.assertTrue(torch.isfinite(expert.mlp[0].weight.grad).all())

    def test_invalid_combinations(self):
        for opts in [dict(qkv_mode='anchor_image'), dict(attention_rope_mode='legacy'),
                     dict(expert_mode='unknown')]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                model_config(dict(self.cfg, uni_attn=self.cfg['uni_attn'] | opts))
