"""End-to-end CPU regression on one real train pair and one validation pair."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from b1_uniattn.config import read

REPO = Path(__file__).resolve().parents[1]


def small_config(tmp):
    cfg = read(REPO / "configs/v1_fpn_s42.json")
    frames = Path(cfg["data"]["root"])
    mass = Path(cfg["data"]["mass_pointcloud_root"])
    frame_index = json.loads((frames / "index.json").read_text(encoding="utf-8"))
    source = Path(frame_index["source_dataset"])
    source_index = json.loads((source / "index.json").read_text(encoding="utf-8"))
    mass_index = json.loads((mass / "index.json").read_text(encoding="utf-8"))
    pairs = [next(row for row in frame_index["pairs"] if row["split"] == split)
             for split in ("train", "validation")]
    keys = {(row["case_uid"], row["pair"]) for row in pairs}

    for name, index in [("frames", frame_index), ("mass", mass_index), ("source", source_index)]:
        folder = tmp / name
        folder.mkdir()
        index["pairs"] = [r for r in index["pairs"] if (r["case_uid"], r["pair"]) in keys]
        for row in index["pairs"]:
            row["directory"] = str(source / row["directory"])
            if name == "frames":
                row["frame_file"] = str(frames / row["frame_file"])
            if name == "mass":
                row["pointcloud_file"] = str(mass / row["pointcloud_file"])
        if name == "frames":
            index["source_dataset"] = str(tmp / "source")
            (folder / "normalization.json").write_bytes((frames / "normalization.json").read_bytes())
        (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    cfg["data"].update(root=str(tmp / "frames"), mass_pointcloud_root=str(tmp / "mass"))
    cfg["training"].update(epochs=2, batch_size=1, num_workers=0, snapshot_every_epochs=1)
    cfg["validation"].update(first_epoch=1, every_epochs=1, interim_case_count=1,
                             pose_steps=2, log_steps=[2], final_steps=[2])
    path = tmp / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


@unittest.skipUnless(os.environ.get("B1_RUN_SMOKE") == "1", "Set B1_RUN_SMOKE=1 for real-data CLI test")
class ResumeTest(unittest.TestCase):
    def test_resume_matches_continuous_training(self):
        def run(module, *args):
            ret = subprocess.run([sys.executable, "-m", "b1_uniattn." + module, "--device", "cpu", *args],
                                 cwd=REPO, capture_output=True, text=True)
            self.assertEqual(ret.returncode, 0, ret.stdout + ret.stderr)

        with tempfile.TemporaryDirectory(prefix="b1-prune-") as folder:
            tmp = Path(folder)
            config = small_config(tmp)
            resumed, continuous = tmp / "resumed", tmp / "continuous"
            train = ["--config", config, "--output", resumed]
            run("train", *train, "--stop-epoch", "1")
            run("train", *train, "--resume", resumed / "checkpoint_last.pt")
            run("train", "--config", config, "--output", continuous)
            for role in ("last", "best", "ema", "ema_best"):
                name = f"checkpoint_{role}.pt"
                a, b = [torch.load(path / name, map_location="cpu", weights_only=False)
                        for path in (resumed, continuous)]
                for key in ("epoch", "global_step", "best_tre", "model_state"):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                if role == "last":
                    self.assertEqual((a["epoch"], a["global_step"]), (2, 2))
                    for key in ("optimizer_state", "scheduler_state", "shuffle_rng", "torch_rng"):
                        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                    self.assertEqual(a["python_rng"], b["python_rng"])
                    np.testing.assert_equal(a["numpy_rng"], b["numpy_rng"])
                report = json.loads((resumed / "final" / f"{role}_2steps.json").read_text())
                self.assertEqual(report["summary"]["num_samples"], 1)
            for role in ("last", "ema"):
                output = tmp / role
                run("evaluate", "--checkpoint", resumed, "--role", role, "--steps", "2",
                    "--output", output, "--index", "0")
                report = json.loads((output / "validation_2steps.json").read_text())
                self.assertEqual(np.shape(report["cases"][0]["pose_matrices"]), (5, 4, 4))
                self.assertTrue((resumed / "snapshots" / "epoch0002_ema.pt").is_file())
