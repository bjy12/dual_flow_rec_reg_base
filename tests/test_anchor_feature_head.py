"""D2-AFH branch isolation, initialization and legacy checkpoint contracts."""
import unittest

import torch

from b1_uniattn.config import model_config
from b1_uniattn.model import UniAttnModel
from b1_uniattn.model.condition import sample_pre_features
from test_encoder_sharing import expected_d2_ablation, make_model, sample, settings


class AnchorFeatureHeadTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_head_config_and_schedule(self):
        for seed in (42, 43):
            for remote in (False, True):
                expected = expected_d2_ablation(seed, remote)
                expected['uni_attn']['anchor_feature_head'] = True
                root = '/root/data-fs/b1-uniattn/runs' if remote else 'H:/code_space/b1-uniattn/runs'
                expected['training']['output_dir'] = f'{root}/baseline2_d2_afh_s{seed}'
                self.assertEqual(settings('d2_afh', seed, remote), expected)
        for key, value in [('anchor_feature_head', 1), ('anchor_feature_head', 'false'), ('dim', 120)]:
            cfg = settings('d2_afh')
            cfg['uni_attn'][key] = value
            with self.assertRaisesRegex(ValueError, 'anchor_feature_head'):
                model_config(cfg)

    def test_paired_initialization(self):
        for seed in (42, 43):
            base = make_model('d2', seed)
            rng = torch.get_rng_state()
            net = make_model('d2_afh', seed)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in net.condition.anchor_feature_head.parameters()), 295168)
            state = net.state_dict()
            for key, value in base.state_dict().items():
                self.assertTrue(torch.equal(state[key], value), key)
            with self.assertRaisesRegex(RuntimeError, 'anchor_feature_head'):
                net.load_state_dict(base.state_dict(), strict=True)

    @torch.no_grad()
    def test_sampling_and_image_token_isolation(self):
        net = make_model('d2_afh')
        c = net.condition
        batch = sample()
        pre, _ = net.encode_images(batch['pre_drr_ap'], batch['intra_drr_ap'])
        features = c.anchor_feature_head(pre)
        self.assertEqual(features.shape, (1, 128, 64, 64))
        tokens, inputs, samples = [], [], []
        hooks = [
            c.register_forward_pre_hook(lambda _, args: inputs.append(args)),
            c.appearance_norm.register_forward_pre_hook(lambda _, args: samples.append(args[0])),
            c.blocks[0].register_forward_pre_hook(lambda _, args: tokens.append(args[0])),
        ]
        try:
            net.encode(batch)
            c.anchor_feature_head.net[-1].weight.zero_()
            net.encode(batch)
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(samples[0].shape, (1, 5, 32, 128))
        torch.testing.assert_close(samples[0], sample_pre_features(features, inputs[0][4]), atol=0, rtol=0)
        self.assertEqual(torch.count_nonzero(samples[1]).item(), 0)
        self.assertEqual(tokens[0].shape, (1, 672, 128))
        self.assertFalse(torch.equal(tokens[0][:, :160], tokens[1][:, :160]))
        self.assertTrue(torch.equal(tokens[0][:, 160:], tokens[1][:, 160:]))

    def test_gradients_to_head_and_shared_encoder(self):
        net = make_model('d2_afh')
        # Block both image paths so only the sampled anchors can train the encoder.
        hook = net.condition.patch_embed.register_forward_pre_hook(
            lambda _, args: (args[0].detach(),))
        try:
            loss = net(sample())['loss']
        finally:
            hook.remove()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (net.condition.anchor_feature_head, net.encoder.smooth, net.encoder.backbone[0],
                       net.encoder.backbone[5][0].conv1, net.condition.patch_embed):
            for name, p in module.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(p.grad.norm().item(), 0, name)

    @torch.no_grad()
    def test_strict_load_and_four_steps(self):
        batch = sample()
        noise = torch.randn_like(batch['q_pre'])
        for variant in ('d2', 'd2_afh'):
            net = make_model(variant)
            cfg = settings(variant)
            if variant == 'd2':
                cfg['uni_attn']['anchor_feature_head'] = False
            restored = UniAttnModel(model_config(cfg)).eval()
            restored.load_state_dict(net.state_dict(), strict=True)
            pred = restored.predict_pose(batch, 4, noise)
            self.assertEqual(pred['pose_matrices'].shape, (1, 5, 4, 4))
            self.assertTrue(torch.isfinite(pred['pose_matrices']).all())
            self.assertFalse(pred['degenerate'].any())
            torch.testing.assert_close(pred, net.predict_pose(batch, 4, noise), atol=0, rtol=0)
