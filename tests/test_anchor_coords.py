import unittest

import torch

from b1_uniattn.config import model_config
from b1_uniattn.geometry import project_cloud
from b1_uniattn.model import UniAttnModel
from test_encoder_sharing import sample, settings


class AnchorCoordinatesTest(unittest.TestCase):
    @torch.no_grad()
    def test_m3_coordinate_modes(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        batch = sample()
        local = batch['pre_mass_points']
        scale = batch['normalization_scale_mm'].view(-1, 1, 1, 1)
        base = settings('d2_afh_m3')
        renderer, pixels = project_cloud(local, batch['frame_pre_lps'][..., :3, 3],
                                         batch['pre_spine_center'], base['geometry']['projector'])
        legacy = torch.cat((local / 50, renderer / scale, pixels / 127.5 - 1), dim=-1)
        uvd = settings('d2_afh_m3_uvd')
        mean = uvd['uni_attn']['anchor_uvd_mean']
        std = uvd['uni_attn']['anchor_uvd_std']
        expected = legacy.clone()
        expected[..., 4] = (800 - renderer[..., 1] - mean[2]) / std[2]
        expected[..., 6] = (pixels[..., 0] / 256 - mean[1]) / std[1]
        expected[..., 7] = (pixels[..., 1] / 256 - mean[0]) / std[0]
        explicit = dict(base, uni_attn=dict(base['uni_attn'], anchor_coord_mode='legacy'))
        weights = UniAttnModel(base).state_dict()
        for cfg, target in [(base, legacy), (explicit, legacy), (uvd, expected)]:
            with self.subTest(mode=cfg['uni_attn'].get('anchor_coord_mode')):
                model = UniAttnModel(model_config(cfg)).eval()
                model.load_state_dict(weights, strict=True)
                captured = []
                hook = model.condition.anchor_geo_mlp.register_forward_pre_hook(
                    lambda module, args: captured.append(args[0]))
                try:
                    result = model.predict_pose(batch, pose_steps=1, noise=torch.zeros_like(batch['q_pre']))
                finally:
                    hook.remove()
                self.assertTrue(torch.isfinite(result['q_intra']).all())
                torch.testing.assert_close(captured[0], target, rtol=0, atol=0)

    def test_invalid_config(self):
        for override in [dict(anchor_coord_mode='unknown'), dict(anchor_uvd_mean=None),
                         dict(anchor_uvd_mean=[1, 2]), dict(anchor_uvd_std=[1, 2, 0]),
                         dict(anchor_uvd_std=[1, float('nan'), 1])]:
            with self.subTest(override=override):
                cfg = settings('d2_afh_m3_uvd')
                cfg['uni_attn'].update(override)
                with self.assertRaises(ValueError):
                    model_config(cfg)

    def test_invalid_projector(self):
        for override in [None, {}, {'nDetector': [0, 256]}, {'DSO': -1}, {'angle_degrees': float('inf')}]:
            with self.subTest(override=override):
                cfg = settings('d2_afh_m3_uvd')
                if not override:
                    cfg['geometry']['projector'] = override
                else:
                    cfg['geometry']['projector'].update(override)
                with self.assertRaises(ValueError):
                    model_config(cfg)
