"""CPU contracts for M3 and optional block-specific rotations."""
import math
import unittest

import torch

from b1_uniattn.config import model_config
from b1_uniattn.model.block_rope import block_attention, make_sdpa_mask, projection_bias_mm
from b1_uniattn.model.condition import UniAttnCondition
from b1_uniattn.model.pose_flow import PoseFlow
from b1_uniattn.model.position import rotate
from test_encoder_sharing import make_model, sample, settings


BIAS = dict(direction='both', sigma_mm=20., strength=.25, cap=2.)
PHYSICS = dict(aa_xyz_rope=True, ip_partial_uv=True, projection_bias=BIAS)


def small_inputs(batch=2):
    pre, intra = torch.randn(2, batch, 128, 12, 12)
    xyz = torch.randn(batch, 5, 2, 3) * 20
    return (pre, intra, torch.randn_like(xyz), xyz, torch.rand(batch, 5, 2, 2) * 44,
            torch.ones(batch, 5, 2), torch.full((batch,), 100.))


class BlockRoPETest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cfg = settings('d2_afh')
        self.projector = cfg['geometry']['projector']
        self.small = dict(cfg['uni_attn'], grid=12, num_points=2)

    def condition(self, **options):
        return UniAttnCondition(**self.small, projector=self.projector, **options)

    def test_configs(self):
        for remote in (False, True):
            for variant, options in [('m3', {}), ('m3_physics', PHYSICS)]:
                expected = settings('d2_afh', remote=remote)
                expected['uni_attn'].update(mask_mode='m3', qkv_mode='shared', **options)
                root = expected['training']['output_dir'].rsplit('/', 1)[0]
                expected['training']['output_dir'] = f'{root}/d2_afh_{variant}_s42'
                self.assertEqual(settings(f'd2_afh_{variant}', remote=remote), expected)
        for bad in [dict(mask_mode='m2'), dict(ip_partial_uv=1), dict(aa_xyz_rope='true'),
                    dict(projection_bias={}), *[dict(projection_bias=BIAS | extra) for extra in
                    [dict(direction='reverse'), dict(sigma_mm=0), dict(cap=float('nan')),
                     dict(strength=-1), dict(cap=True), dict(scale=10)]]]:
            cfg = settings('d2_afh')
            cfg['uni_attn'].update(bad)
            with self.assertRaises(ValueError):
                model_config(cfg)
        with self.assertRaisesRegex(ValueError, 'projector'):
            UniAttnCondition(**self.small, projection_bias=BIAS)

    def test_depth_spacing_and_clipping(self):
        pixels = torch.tensor([[[[6., 22.]]]]).expand(1, 1, 3, 2)
        centers = torch.tensor([[6., 22.], [6., 38.], [22., 22.]])
        xyz = torch.zeros(1, 1, 3, 3)
        xyz[0, 0, :, 1] = torch.tensor([-100., 0., 100.])
        opts = dict(BIAS, sigma_mm=1., strength=2., cap=1000.)
        def penalty():
            return -projection_bias_mm(pixels, xyz, centers, self.projector, opts)[0]
        d = penalty().sqrt()
        self.assertEqual(d[:, 0].sum(), 0)
        torch.testing.assert_close(d[:, 1], torch.tensor([17.01818, 15.12727, 13.23636]))
        self.projector.update(dDetector=[.65, 1.3], angle_degrees=0)
        xyz[..., 0] = xyz[..., 1]
        torch.testing.assert_close(penalty().sqrt(), d * torch.tensor([1., 1., .5]))
        opts['cap'] = 2.
        self.assertTrue((penalty()[:, 1:] == 2).all())
        for invalid in [800., float('inf'), float('nan')]:
            xyz[..., 0] = invalid
            with self.assertRaises(ValueError):
                penalty()
        xyz.zero_()
        centers[0, 1] = float('inf')
        with self.assertRaises(ValueError):
            penalty()

    def test_bias_only_joint_denominator(self):
        c = self.condition(projection_bias=dict(BIAS, direction='a_to_i'))
        captured = []
        handle = c.blocks[0].register_forward_pre_hook(lambda _, args: captured.append(args))
        try:
            with torch.no_grad():
                c(*small_inputs())
        finally:
            handle.remove()
        _, _, mask, aa, ip = captured[0]
        self.assertIsNone(aa)
        self.assertIsNone(ip)
        self.assertTrue((mask[:, :, :10, 10:19] < 0).all())
        self.assertTrue((mask[:, :, 10:] == 0).all())
        # Equal logits and equal block lengths: shifting all AI logits by -1 changes
        # total image mass from 1/2 to 1/(1+e), with no contribution from P.
        zeros = torch.zeros(1, 4, 3, 32)
        values = zeros.clone()
        values[:, :, 1] = 1
        values[:, :, 2] = 100
        phases = (torch.ones_like(zeros[..., ::2]), torch.zeros_like(zeros[..., ::2]))
        aa = tuple(x[:, 2:, :1] for x in phases)
        allowed = torch.ones(3, 3, dtype=torch.bool)
        allowed[0, 2] = False
        for penalty in (0., 1.):
            mask = make_sdpa_mask(allowed, torch.full((1, 1, 1), -penalty), 'a_to_i')
            out = block_attention(zeros, zeros, values, phases, mask, 1, aa)
            torch.testing.assert_close(out[:, :, 0], torch.full_like(out[:, :, 0], 1 / (1 + math.exp(penalty))))

    def test_original_phases_match_sdpa_through_six_layers(self):
        c = self.condition()
        flow = PoseFlow(**settings('d2_afh')['pose_model'])
        inputs = small_inputs()
        for x in inputs[:2]:
            x.requires_grad_()
        state, prior = torch.randn(2, 2, 5, 9)
        time = torch.rand(2)

        def run():
            m, g = c(*inputs)
            velocity = flow(state, time, m, g, prior)
            loss = m[..., 0].mean() + g[..., 1].mean() + velocity.square().mean()
            grads = torch.autograd.grad(loss, (*inputs[:2], *c.parameters()))
            return m, g, velocity, grads

        def original_views(_, args):
            tokens, phases, mask = args[:3]
            aa = tuple(x[:, 2:, :10] for x in phases)
            ip = tuple(x[:, :, 10:19] for x in phases)
            return tokens, phases, mask, aa, ip

        expected = run()
        handles = [block.register_forward_pre_hook(original_views) for block in c.blocks]
        try:
            torch.testing.assert_close(run(), expected, atol=1e-5, rtol=1e-4)
        finally:
            for handle in handles:
                handle.remove()

    def test_bias_directions_mask_and_zero_strength(self):
        base = self.condition()
        off = UniAttnCondition(**self.small, projection_bias=dict(BIAS, strength=0))
        off.load_state_dict(base.state_dict(), strict=True)
        inputs = small_inputs()
        torch.testing.assert_close(off(*inputs), base(*inputs), atol=0, rtol=0)
        allowed = self.condition(mask_mode='m3').attn_mask
        expected = torch.ones(28, 28, dtype=torch.bool)
        expected[:10, 19:] = expected[19:, :19] = False
        self.assertTrue(torch.equal(allowed, expected))
        for b in (2, 4):
            bias = -torch.rand(b, 10, 9)
            for direction in ('a_to_i', 'i_to_a', 'both'):
                mask = make_sdpa_mask(allowed, bias, direction)
                ref = torch.zeros(b, 1, 28, 28).masked_fill(~expected, -torch.inf)
                if direction != 'i_to_a':
                    ref[:, 0, :10, 10:19] = bias
                if direction != 'a_to_i':
                    ref[:, 0, 10:19, :10] = bias.mT
                torch.testing.assert_close(mask, ref, atol=0, rtol=0)

    @torch.no_grad()
    def test_m3_pre_isolation_all_six_layers(self):
        inputs = small_inputs()
        changed = (inputs[0], *small_inputs()[1:])
        for options in ({}, PHYSICS):
            c = self.condition(mask_mode='m3', **options)
            outputs = []
            handles = [block.register_forward_hook(lambda _, args, out: outputs.append(out)) for block in c.blocks]
            try:
                c(*inputs)
                c(*changed)
            finally:
                for handle in handles:
                    handle.remove()
            self.assertEqual(len(outputs), 12)
            for x, y in zip(outputs[:6], outputs[6:]):
                self.assertFalse(torch.equal(x[:, :10], y[:, :10]))
                self.assertFalse(torch.equal(x[:, 10:19], y[:, 10:19]))
                torch.testing.assert_close(x[:, 19:], y[:, 19:], rtol=0, atol=0)

    def test_rotations_full_size_and_strict_compatibility(self):
        base = make_model('d2_afh')
        rng = torch.get_rng_state()
        model = make_model('d2_afh_m3_physics')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        model.load_state_dict(base.state_dict(), strict=True)
        base.load_state_dict(model.state_dict(), strict=True)
        c = model.condition
        self.assertEqual(c.centers_px[[0, 1, -1]].tolist(), [[6., 6.], [6., 22.], [246., 246.]])
        self.assertAlmostEqual(c.patch_mm, 15.127272727)
        for axis in range(3):
            freq = c.xyz_rope.freqs[0, c.xyz_rope.axis_idx[0] == axis]
            torch.testing.assert_close(freq, (math.pi / 16) ** torch.linspace(0, 1, len(freq)))
        for h, n in enumerate((8, 8, 6, 6)):
            selected = torch.where(c.ip_pairs[0, h, 0])[0]
            self.assertEqual(len(selected), 8)
            self.assertEqual(selected[[0, 3, 4, 7]].tolist(), [0, n-1, n, 2*n-1])
        batch = sample()
        captured = []
        handle = c.blocks[0].register_forward_pre_hook(lambda _, args: captured.append(args))
        try:
            m, g = model.encode(batch)
        finally:
            handle.remove()
        _, phases, mask, aa, ip = captured[0]
        self.assertEqual(mask.shape, (1, 1, 672, 672))
        xyz = batch['pre_mass_points'] + batch['frame_pre_lps'][..., None, :3, 3]
        xyz = xyz.flatten(1, 2)
        torch.testing.assert_close(aa, c.xyz_rope(xyz / c.patch_mm))
        shifted = c.xyz_rope((xyz + torch.tensor([5., -13., 20.])) / c.patch_mm)
        q, k = torch.randn(2, 1, 2, 160, 32)
        def scores(phase):
            return rotate(q, phase) @ rotate(k, phase).mT
        torch.testing.assert_close(scores(aa), scores(shifted), atol=1e-5, rtol=1e-4)
        for actual, original, neutral in zip(ip, phases, [1., 0.]):
            torch.testing.assert_close(actual, torch.where(c.ip_pairs, original[:, :, 160:416], neutral))
        self.assertEqual(m.shape, (1, 5, 128))
        self.assertEqual(g.shape, (1, 128))
        self.assertTrue(torch.isfinite(m).all() and torch.isfinite(g).all())

    def test_dense_reference_outputs_and_qkv_gradients(self):
        # Compute every logit independently of the row-wise implementation.
        for options in ({}, dict(aa_xyz_rope=True), dict(ip_partial_uv=True), PHYSICS):
            c = self.condition(mask_mode='m3', **options)
            captured = []
            handle = c.blocks[0].register_forward_pre_hook(lambda _, args: captured.append(args))
            try:
                with torch.no_grad():
                    c(*small_inputs())
            finally:
                handle.remove()
            _, phases, mask, aa, ip = captured[0]
            q, k, v = [torch.randn(2, 4, 28, 32, requires_grad=True) for _ in range(3)]
            out = block_attention(q, k, v, phases, mask, 10, aa, ip)
            scores = rotate(q, phases) @ rotate(k, phases).mT
            if aa is not None:
                scores[:, 2:, :10, :10] = rotate(q[:, 2:, :10], aa) @ rotate(k[:, 2:, :10], aa).mT
            if ip is not None:
                scores[:, :, 10:19, 19:] = rotate(q[:, :, 10:19], ip) @ rotate(k[:, :, 19:], ip).mT
            logits = scores / math.sqrt(32)
            logits = logits.masked_fill(~mask, -torch.inf) if mask.dtype == torch.bool else logits + mask
            ref = logits.softmax(-1) @ v
            grad = torch.randn_like(out)
            def results(y):
                return y, torch.autograd.grad(y, (q, k, v), grad)
            torch.testing.assert_close(results(out), results(ref), atol=1e-5, rtol=1e-4)

    def test_all_qkv_modes_with_physics(self):
        for mode in ('shared', 'anchor_image', 'split_three'):
            c = self.condition(mask_mode='m3', qkv_mode=mode, **PHYSICS)
            old = self.condition(qkv_mode=mode)
            c.load_state_dict(old.state_dict(), strict=True)
            old.load_state_dict(c.state_dict(), strict=True)
            m, g = c(*small_inputs())
            (m[..., 0].mean() + g[..., 0].mean()).backward()
            for name, param in c.blocks.named_parameters():
                if 'qkv' in name:
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                    self.assertGreater(param.grad.norm().item(), 0, name)
