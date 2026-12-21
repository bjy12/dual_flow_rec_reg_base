"""Baseline 2 default configuration and dispatch contracts."""
import sys
import unittest
from unittest.mock import patch

from b1_uniattn.config import read
from b1_uniattn.train import default_config


class Baseline2Test(unittest.TestCase):
    def test_platform_defaults(self):
        for platform, suffix, root in [('win32', '', 'H:/code_space/b1-uniattn/runs'),
                                       ('linux', '_3090', '/root/data-fs/b1-uniattn/runs')]:
            with self.subTest(platform=platform), patch.object(sys, 'platform', platform):
                path = default_config()
                self.assertEqual(path.name, f'v1_fpn_fast_d2_afh_s42{suffix}.json')
                cfg = read(path)
                self.assertEqual(cfg['encoder']['sharing'], 'split_layer1')
                self.assertTrue(cfg['uni_attn']['anchor_feature_head'])
                self.assertEqual(cfg['uni_attn'].get('m_pool_heads', 1), 1)
                self.assertEqual(cfg['pose_model'].get('m_proj_mode', 'full'), 'full')
                self.assertEqual(cfg['training']['output_dir'], f'{root}/baseline2_d2_afh_s42')
                self.assertEqual(cfg['training']['epochs'], 230)
