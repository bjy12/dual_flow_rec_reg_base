"""Train the four s42 pose variants serially on exp_3090."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", metavar="RUN_NAME",
                        help="Run one epoch per variant in separate demo directories")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    jobs = []
    for variant in ("a1_nosa", "a2_nosa", "a1_sa", "a2_sa"):
        config = root / "configs" / f"v1_fpn_fast_{variant}_s42_3090.json"
        settings = json.loads(config.read_text(encoding="utf-8"))
        output = Path(settings["training"]["output_dir"])
        if args.demo:
            if Path(args.demo).name != args.demo or args.demo in (".", ".."):
                parser.error("--demo expects a directory name")
            output = output.parent / args.demo / output.name
        if output.exists() and any(output.iterdir()):
            parser.error(f"Training output already contains files: {output}")
        jobs.append((variant, config, output))

    for variant, config, output in jobs:
        command = [sys.executable, "-u", "-m", "b1_uniattn.train",
                   "--config", str(config), "--output", str(output), "--below-normal"]
        if args.demo:
            command.extend(["--stop-epoch", "1"])
        print(f"Starting {variant} in {output}", flush=True)
        start = perf_counter()
        subprocess.run(command, cwd=root, check=True)
        print(f"Completed {variant} in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
