"""Run the two RTX 3090 experiments in order, including their final evaluations."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Parent directory for both seeds")
    parser.add_argument("--prefix", default="v1_fpn_fast_d2_afh", choices=("v1_fpn_fast_d2_afh", "v1_fpn", "v1_fpn_fast"),
                        help="Config family: configs/<prefix>_s{42,43}_3090.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for seed in (42, 43):
        exp = f"{args.prefix}_s{seed}"
        config = root / "configs" / f"{exp}_3090.json"
        out = args.output.resolve() / exp
        print(f"Starting {exp} in {out}", flush=True)
        cmd = [sys.executable, "-u", "-m", "b1_uniattn.train", "--config", str(config),
               "--output", str(out)]
        if args.prefix != "v1_fpn":
            cmd.append("--below-normal")
        subprocess.run(cmd, cwd=root, check=True)
        print(f"Completed {exp}", flush=True)


if __name__ == "__main__":
    main()
