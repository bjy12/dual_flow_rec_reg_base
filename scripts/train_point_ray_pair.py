"""Gate the two seed-42 point-ray runs on successful one-epoch smoke checks."""
import json
import math
import subprocess
import sys
from pathlib import Path

import torch


def run(parent, variant, smoke):
    name = f"d2_afh_m3_{variant}_s42"
    out = parent / (name + "_smoke1" if smoke else name)
    out.mkdir(exist_ok=False)
    cfg = Path("configs") / f"v1_fpn_fast_{name}_3090.json"
    cmd = [sys.executable, "-u", "-m", "b1_uniattn.train", "--config", str(cfg),
           "--output", str(out), "--below-normal"]
    if smoke:
        cmd.extend(["--stop-epoch", "1"])
    print(f"Starting {out.name}", flush=True)
    subprocess.run(cmd, check=True)
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    epoch = 1 if smoke else 230
    row = rows[-1]
    if len(rows) != epoch or (row["epoch"], row["global_step"]) != (epoch, 555 * epoch):
        raise RuntimeError(f"Incomplete metrics for {out}")
    if not all(math.isfinite(v) for v in row["train"].values()):
        raise RuntimeError(f"Nonfinite train metrics for {out}")
    for role in ("last", "ema"):
        ckpt = torch.load(out / f"checkpoint_{role}.pt", map_location="cpu", weights_only=False)
        if (ckpt["epoch"], ckpt["global_step"]) != (epoch, row["global_step"]):
            raise RuntimeError(f"Checkpoint mismatch: {out} {role}")
        if not all(torch.isfinite(x).all() for x in ckpt["model_state"].values()):
            raise RuntimeError(f"Nonfinite weights: {out} {role}")
    if not smoke:
        for role in ("last", "ema_best", "ema"):
            for steps in (2, 4):
                json.loads((out / "final" / f"{role}_{steps}steps.json").read_text())
    print(f"Verified {out.name} epoch={epoch} step={row['global_step']}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    parent = Path(sys.argv[1])
    parent.mkdir(exist_ok=False)
    for smoke in (True, False):
        for variant in ("point_ray", "point_ray_dual"):
            run(parent, variant, smoke)
