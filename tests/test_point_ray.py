import math
import unittest

import torch

from b1_uniattn.config import model_config
from b1_uniattn.model import UniAttnModel
from b1_uniattn.model.block_rope import PointRayPhases, detector_offsets_mm, point_ray_attention
from b1_uniattn.model.position import rotate
from test_encoder_sharing import sample, settings


def dense_reference(q, k, v, angles, anchors):
    """Build one masked score matrix from independent key-minus-query phase angles."""
    xyz, uv, ray = angles
    patches = uv.size(1)
    length = anchors + 2 * patches
    relative = q.new_zeros(q.size(0), length, length, 16)
    a, i, p = slice(0, anchors), slice(anchors, anchors + patches), slice(anchors + patches, length)
    relative[:, a, a] = xyz[:, None] - xyz[:, :, None]
    relative[:, a, i] = ray
    relative[:, i, a] = -ray.transpose(1, 2)
    uv_difference = uv[:, None] - uv[:, :, None]
    for row, col in ((i, i), (i, p), (p, p)):
        relative[:, row, col] = uv_difference
    # Complex multiplication is independent of the production even/odd real rotation.
    rot = torch.polar(torch.ones_like(relative), relative)[:, None]
    qc = torch.view_as_complex(q.contiguous().reshape(*q.shape[:-1], 16, 2))
    kc = torch.view_as_complex(k.contiguous().reshape(*k.shape[:-1], 16, 2))
    scores = (qc.conj().unsqueeze(-2) * kc.unsqueeze(-3) * rot).real.sum(-1) / math.sqrt(32)
    allowed = torch.ones(length, length, dtype=torch.bool)
    allowed[a, p] = False
    allowed[p, :anchors + patches] = False
    return scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v


class PointRayTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.cfg = settings('d2_afh_m3_point_ray')

    def test_physical_geometry(self):
        projector = self.cfg['geometry']['projector']
        xyz = torch.zeros(1, 1, 2, 3)
        xyz[..., 1] = torch.tensor([20., -20.])
        pixels = torch.tensor([[[[118., 102.], [118., 102.]]]])
        centers = torch.tensor([[118., 118.], [118., 102.]])
        mm = detector_offsets_mm(pixels, xyz, centers, projector)
        expected = torch.tensor([780., 820.]) * (16 * 1.3 / 1100)
        torch.testing.assert_close(mm[0, :, 0, 1], expected)
        self.assertTrue((mm[:, :, 1] == 0).all())
        # Separate detector axes and independently verify first frequency of u, v, depth.
        projector = dict(projector, dDetector=[2., 1.])
        centers[0, 0] += 3
        builder = PointRayPhases(16, 4, projector, 5., 160.)
        _, _, (cos, sin) = builder(pixels, xyz, centers, torch.zeros(2, 3))
        depth = torch.tensor([780., 820.])
        expected = torch.stack((16 * depth / (1100 * builder.patch_mm),
                                3 * 2 * depth / (1100 * builder.patch_mm),
                                torch.tensor([-20., 20.]) / 5), -1)
        torch.testing.assert_close(cos[0, 0, :, 0][:, [0, 6, 12]], expected.cos())
        torch.testing.assert_close(sin[0, 0, :, 0][:, [0, 6, 12]], expected.sin())
        torch.testing.assert_close(sin[0, 0, :, 1, 12], expected[:, 2].sin())

    def test_dense_outputs_gradients_and_head_uniformity(self):
        batch, anchors, patches = 2, 3, 4
        length = anchors + 2 * patches
        angles = [torch.randn(batch, anchors, 16), torch.randn(1, patches, 16),
                  torch.randn(batch, anchors, patches, 16)]
        phases = [(a[:, None].cos(), a[:, None].sin()) for a in angles]
        q, k, v = [torch.randn(batch, 4, length, 32, requires_grad=True) for _ in range(3)]
        out = point_ray_attention(q, k, v, phases, anchors, chunk_size=2)
        ref = dense_reference(q, k, v, angles, anchors)
        torch.testing.assert_close(out, ref)
        weight = torch.randn_like(out)
        for actual, expected in zip(torch.autograd.grad(out, (q, k, v), weight),
                                    torch.autograd.grad(ref, (q, k, v), weight)):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        same = [x[:, :1].expand_as(x) for x in (q, k, v)]
        out = point_ray_attention(*same, phases, anchors)
        torch.testing.assert_close(out, out[:, :1].expand_as(out))
        # Values as indicators reveal every individual softmax weight, including blocked edges.
        indicators = torch.eye(length).expand(batch, 4, length, length)
        weights = point_ray_attention(q*0, k, indicators, phases, anchors)
        torch.testing.assert_close(weights, dense_reference(q*0, k, indicators, angles, anchors))

    def test_xyz_translation_and_uv_grid(self):
        xyz = torch.randn(1, 1, 3, 3) * 12
        patch_coords = torch.tensor([[1., 2., 0.], [3., 1., 0.]])
        builder = PointRayPhases(16, 4, self.cfg['geometry']['projector'], 5., 160.)
        q, k = torch.randn(2, 1, 4, 3, 32)
        def aa_scores(coords):
            phases = builder.xyz(coords.flatten(1, 2) / builder.patch_mm)
            return rotate(q, phases) @ rotate(k, phases).transpose(-2, -1)
        scores = aa_scores(xyz)
        torch.testing.assert_close(aa_scores(xyz + torch.tensor([12., -7., 23.])), scores)
        xyz[:, :, 1, 0] += 20
        self.assertFalse(torch.allclose(aa_scores(xyz), scores))
        cos, sin = builder.uv(patch_coords[None])
        freq = (math.pi / 16) ** torch.linspace(0, 1, 8)
        angles = torch.cat([patch_coords[:, axis:axis+1] * freq for axis in (0, 1)], -1)
        torch.testing.assert_close(cos[0, 0], angles.cos())
        torch.testing.assert_close(sin[0, 0], angles.sin())

    def test_config_and_model_entry_points(self):
        model = UniAttnModel(model_config(self.cfg)).eval()
        original = UniAttnModel(settings('d2_afh_m3'))
        model.load_state_dict(original.state_dict(), strict=True)
        batch = sample()
        model(batch)['loss'].backward()
        self.assertTrue(torch.isfinite(model.condition.blocks[0].qkv.weight.grad).all())
        pred = model.predict_pose(batch, pose_steps=1)
        self.assertEqual(pred['q_intra'].shape, (1, 5, 9))
        self.assertTrue(torch.isfinite(pred['q_intra']).all())
        for override in (dict(mask_mode='baseline'), dict(aa_xyz_rope=True), dict(ip_partial_uv=True),
                         dict(qkv_mode='split_three'), dict(num_heads=2), dict(attention_rope_mode='typo')):
            with self.subTest(override=override), self.assertRaises(ValueError):
                model_config(dict(self.cfg, uni_attn=self.cfg['uni_attn'] | override))
