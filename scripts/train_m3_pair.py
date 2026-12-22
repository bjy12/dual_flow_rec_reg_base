"""Serial RTX 3090 smoke and full runs of M3 and M3-RoPE, seed 42."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("/root/data-fs/b1-uniattn/runs")
NAMES = ("d2_afh_m3_s42", "d2_afh_m3_rope_s42")


def main():
    jobs = []
    for smoke in (True, False):
        for name in NAMES:
            cfg = ROOT / "configs" / f"v1_fpn_fast_{name}_3090.json"
            data = json.loads(cfg.read_text())
            attn = data["uni_attn"]
            rope = name == NAMES[1]
            if (attn["mask_mode"] != "m3" or attn["qkv_mode"] != "shared"
                    or attn.get("aa_xyz_rope", False) != rope or attn.get("ip_partial_uv", False) != rope
                    or "projection_bias" in attn or data["training"]["seed"] != 42
                    or data["training"]["epochs"] != 230 or Path(data["training"]["output_dir"]) != RUNS / name):
                raise ValueError(cfg)
            out = RUNS / (name + ("_smoke" if smoke else ""))
            if out.exists():
                raise FileExistsError(out)
            jobs.append((cfg, out, smoke))
    for cfg, out, smoke in jobs:
        cmd = [sys.executable, "-u", "-m", "b1_uniattn.train", "--config", str(cfg),
               "--output", str(out), "--below-normal"]
        if smoke:
            cmd += ["--stop-epoch", "1"]
        print("START", out, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        rows = (out / "metrics.jsonl").read_text().splitlines()
        end = 1 if smoke else 230
        if len(rows) != end or json.loads(rows[-1])["epoch"] != end:
            raise RuntimeError(f"Incomplete metrics in {out}")
        required = ["checkpoint_last.pt", "checkpoint_ema.pt", "config.json"]
        if not smoke:
            required += [f"final/{role}_{n}steps.json" for role in ("ema_best", "ema", "last") for n in (2, 4)]
        for filename in required:
            if not (out / filename).stat().st_size:
                raise RuntimeError(f"Empty {out / filename}")
        print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
