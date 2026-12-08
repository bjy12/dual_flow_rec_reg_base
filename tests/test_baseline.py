"""Pose encoding, checkpoint I/O, and fresh-training regression tests."""
import tempfile
import unittest
from pathlib import Path

import torch

from b1_uniattn.checkpoint import save_checkpoint
from b1_uniattn.train import optimizer_for
from b1_uniattn.config import read, runtime
from b1_uniattn.dataset import UniAttnDataset
from b1_uniattn.model import UniAttnModel
from b1_uniattn.pose_codec import encode, frame_from_q

CONFIG = Path(__file__).resolve().parents[1] / "configs/v1_fpn_s42.json"


class BaselineTest(unittest.TestCase):
    def test_frame_round_trip(self):
        rotation = torch.eye(3).expand(5, 3, 3)
        positions = torch.arange(15).reshape(5, 3).float()
        origin = torch.tensor([10., -5., 3.])
        scale = torch.tensor(29.)
        q = encode(positions, rotation)
        frame, invalid = frame_from_q(q, origin, scale)
        self.assertFalse(invalid.any())
        torch.testing.assert_close(frame[:, :3, 3], positions * scale + origin)
        torch.testing.assert_close(frame[:, :3, :3], rotation, atol=1e-5, rtol=0)

    def test_untrained_checkpoint_round_trip(self):
        cfg = read(CONFIG)
        runtime(cfg)
        model = UniAttnModel(cfg)
        settings = cfg["training"]
        optimizer, scheduler = optimizer_for(model, settings, settings["warmup_steps"])
        shuffle = torch.Generator().manual_seed(settings["seed"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint_last.pt"
            save_checkpoint(path, model, optimizer, scheduler, shuffle, cfg, "training", 0, 0, float("inf"))
            saved = torch.load(path, map_location="cpu", weights_only=False)
        restored = UniAttnModel(cfg)
        restored.load_state_dict(saved["model_state"], strict=True)
        other_opt, other_scheduler = optimizer_for(restored, settings, settings["warmup_steps"])
        other_opt.load_state_dict(saved["optimizer_state"])
        other_scheduler.load_state_dict(saved["scheduler_state"])
        self.assertEqual(saved["epoch"], 0)
        self.assertEqual(saved["global_step"], 0)
        self.assertEqual(other_opt.state_dict(), optimizer.state_dict())
        self.assertEqual(other_scheduler.state_dict(), scheduler.state_dict())
        self.assertTrue(torch.equal(shuffle.get_state(), saved["shuffle_rng"]))
        torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)

    def test_model_forward_backward_and_predict_pose(self):
        cfg = read(CONFIG)
        if not Path(cfg['data']['root']).exists():
            self.skipTest('Training dataset required')
        runtime(cfg)
        sample = UniAttnDataset.from_config(cfg)[0]
        self.assertNotIn('pre_pointcloud', sample)
        self.assertEqual(sample['pre_mass_points'].shape, (5, cfg['uni_attn']['num_points'], 3))
        batch = {k: v.unsqueeze(0) for k, v in sample.items() if torch.is_tensor(v)}
        self.assertTrue(all(v.isfinite().all() for v in batch.values()))
        model = UniAttnModel(cfg)
        loss = model(batch)['loss']
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.isfinite().all(), name)
        model.eval()
        noise = torch.randn_like(batch['q_pre'])
        torch.testing.assert_close(model.predict_pose(batch, 4, noise),
                                   model.predict_pose(batch, 4, noise), atol=0, rtol=0)
