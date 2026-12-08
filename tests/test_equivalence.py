import os
import sys
import unittest
from pathlib import Path

import torch

from b1_uniattn.config import read, resolve_data, runtime
from b1_uniattn.dataset import UniAttnDataset
from b1_uniattn.checkpoint import load_model

CONFIG = Path(__file__).resolve().parents[1] / "configs/v1_fpn_s42.json"


class EquivalenceTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("B1_REFERENCE_ROOT"), "Original workspace required")
    @torch.no_grad()
    def test_trained_equivalence(self):
        original = Path(os.environ["B1_REFERENCE_ROOT"]).resolve()
        sys.path.insert(0, str(original))
        self.addCleanup(sys.path.remove, str(original))
        from b1_uni_attn_v1.model import UniAttnModel as OriginalModel
        from b1_uni_attn_v1.dataset import UniAttnDataset as OriginalDataset

        cfg = read(CONFIG)
        runtime(cfg)
        path = original / "b1_uni_attn_v1/runs/v1_fpn_s42/snapshots/epoch0100_ema.pt"
        saved = torch.load(path, map_location="cpu", weights_only=False)
        old_cfg = saved["config"]
        resolve_data(old_cfg, original)
        reference = OriginalModel(old_cfg).eval()
        reference.load_state_dict(saved["model_state"], strict=True)
        model, _ = load_model(path, torch.device("cpu"), original)
        self.assertEqual(list(dict(model.named_parameters())), list(dict(reference.named_parameters())))
        torch.testing.assert_close(dict(model.named_buffers()), dict(reference.named_buffers()), atol=0, rtol=0)
        for split in ("train", "validation"):
            options = dict(split=split, evaluation=split == "validation")
            new_data = UniAttnDataset.from_config(cfg, **options)
            old_data = OriginalDataset.from_config(old_cfg, **options)
            cases = {}
            for index, row in enumerate(new_data.records):
                cases.setdefault(row['case_uid'], index)
                if len(cases) == 3:
                    break
            self.assertEqual(len(cases), 3)
            for index in cases.values():
                new_sample = new_data[index]
                old_sample = old_data[index]
                self.assertEqual(set(new_sample), set(old_sample) - {'pre_pointcloud'})
                for key, value in new_sample.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(value, old_sample[key], atol=0, rtol=0)
                    else:
                        self.assertEqual(value, old_sample[key])
                batch = {k: v.unsqueeze(0) for k, v in new_sample.items() if torch.is_tensor(v)}
                old_batch = {k: v.unsqueeze(0) for k, v in old_sample.items() if torch.is_tensor(v)}
                torch.manual_seed(42 + index)
                noise = torch.randn_like(batch["q_pre"])
                torch.testing.assert_close(model.encode(batch), reference.encode(old_batch), atol=0, rtol=0)
                torch.testing.assert_close(model.predict_pose(batch, 4, noise),
                                           reference.predict_pose(old_batch, 4, noise), atol=0, rtol=0)
                torch.manual_seed(42)
                reference_loss = reference(old_batch)
                torch.manual_seed(42)
                torch.testing.assert_close(model(batch), reference_loss, atol=0, rtol=0)
                if split == "train" and index == next(iter(cases.values())):
                    with torch.enable_grad():
                        for net, inputs in ((reference, old_batch), (model, batch)):
                            torch.manual_seed(42)
                            net(inputs)["loss"].backward()
                    old_params = dict(reference.named_parameters())
                    for name, param in model.named_parameters():
                        torch.testing.assert_close(param.grad, old_params[name].grad, atol=0, rtol=0)
