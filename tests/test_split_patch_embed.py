"""D2-SplitPatch keeps paired initial predictions and a shared image projection."""
import unittest

import torch

from b1_uniattn.config import model_config
from b1_uniattn.model import UniAttnModel
from test_encoder_sharing import expected_d2_ablation, make_model, sample, settings


class SplitPatchEmbedTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_configs(self):
        for seed in (42, 43):
            for remote in (False, True):
                expected = expected_d2_ablation(seed, remote)
                expected['uni_attn']['split_patch_embed'] = True
                root = '/root/data-fs/b1-uniattn/runs' if remote else 'H:/code_space/b1-uniattn/runs'
                expected['training']['output_dir'] = f'{root}/d2_splitpatch_v1_s{seed}'
                self.assertEqual(settings('d2_splitpatch', seed, remote), expected)
        for invalid in ('false', 1, None):
            cfg = settings('d2')
            cfg['uni_attn']['split_patch_embed'] = invalid
            with self.assertRaisesRegex(ValueError, 'split_patch_embed'):
                model_config(cfg)

    @torch.no_grad()
    def test_equal_start_independent_storage_and_four_steps(self):
        batch = sample()
        noise = torch.randn_like(batch['q_pre'])
        for seed in (42, 43):
            base = make_model('d2', seed)
            rng = torch.get_rng_state()
            net = make_model('d2_splitpatch', seed)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in net.parameters()), 6_417_547)
            state = net.state_dict()
            for key, value in base.state_dict().items():
                self.assertTrue(torch.equal(state[key], value), key)
            c = net.condition
            for p, q in zip(c.patch_embed.parameters(), c.intra_patch_embed.parameters()):
                self.assertTrue(torch.equal(p, q))
                self.assertNotEqual(p.data_ptr(), q.data_ptr())
            torch.testing.assert_close(net.encode(batch), base.encode(batch), atol=0, rtol=0)
            torch.testing.assert_close(net.predict_pose(batch, 4, noise), base.predict_pose(batch, 4, noise),
                                       atol=0, rtol=0)

    @torch.no_grad()
    def test_image_routing_before_attention_and_shared_projection(self):
        net = make_model('d2_splitpatch')
        c = net.condition
        batch = sample()
        tokens, projected = [], []
        hooks = [
            c.blocks[0].register_forward_pre_hook(lambda _, args: tokens.append(args[0])),
            c.img_app_proj.register_forward_hook(lambda _, args, out: projected.append(out)),
        ]
        try:
            net.encode(batch)
            c.intra_patch_embed.proj.weight.zero_()
            net.encode(batch)
            c.patch_embed.proj.weight.zero_()
            net.encode(batch)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual([x.shape for x in projected], [(1, 256, 128)] * 6)
        # Sequence order is anchors, intra, pre. Each mutation affects only its own tokens.
        a, i, p = tokens[0].split((160, 256, 256), dim=1)
        a1, i1, p1 = tokens[1].split((160, 256, 256), dim=1)
        a2, i2, p2 = tokens[2].split((160, 256, 256), dim=1)
        self.assertTrue(torch.equal(a, a1) and torch.equal(a, a2))
        self.assertFalse(torch.equal(i, i1))
        self.assertTrue(torch.equal(p, p1))
        self.assertTrue(torch.equal(i1, i2))
        self.assertFalse(torch.equal(p1, p2))

    def test_split_gradients_recover_shared_gradient(self):
        batch = sample()
        base = make_model('d2')
        net = make_model('d2_splitpatch')
        for model in (base, net):
            torch.manual_seed(2026)
            model(batch)['loss'].backward()
        c = net.condition
        for name, shared in base.condition.patch_embed.named_parameters():
            pre = c.patch_embed.get_parameter(name).grad
            intra = c.intra_patch_embed.get_parameter(name).grad
            for grad in (pre, intra):
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.norm().item(), 0)
            self.assertFalse(torch.equal(pre, intra))
            torch.testing.assert_close(pre + intra, shared.grad, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(c.img_app_proj.weight.grad, base.condition.img_app_proj.weight.grad)

    def test_strict_state_dict_round_trip(self):
        cfg = settings('d2')
        cfg['uni_attn']['split_patch_embed'] = False
        legacy = make_model('d2')
        UniAttnModel(model_config(cfg)).load_state_dict(legacy.state_dict(), strict=True)
        net = make_model('d2_splitpatch')
        with self.assertRaisesRegex(RuntimeError, 'intra_patch_embed'):
            net.load_state_dict(legacy.state_dict(), strict=True)
        with torch.no_grad():
            net.condition.intra_patch_embed.proj.bias.add_(1)
        restored = UniAttnModel(settings('d2_splitpatch'))
        restored.load_state_dict(net.state_dict(), strict=True)
        torch.testing.assert_close(restored.state_dict(), net.state_dict(), atol=0, rtol=0)
