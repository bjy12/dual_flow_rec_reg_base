"""Train selected s42 pose variants on exp_3090, serially or two at a time."""
import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter


def run_group(jobs, root):
    """Finish all jobs in this group before the caller starts the next group."""
    def train(job):
        variant, command, output, log_path = job
        print(f"Starting {variant} in {output}", flush=True)
        start = perf_counter()
        if log_path is None:
            subprocess.run(command, cwd=root, check=True)
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"{variant} log: {log_path}", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f"Completed {variant} in {perf_counter() - start:.1f} s", flush=True)

    if len(jobs) == 1:
        train(jobs[0])
    else:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            list(pool.map(train, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", metavar="RUN_NAME",
                        help="Run one epoch per variant in separate demo directories")
    parser.add_argument("--parallel-pairs", action="store_true",
                        help="Train consecutive pairs of selected variants together")
    parser.add_argument("--variants", default="a1_nosa,a2_nosa,a1_sa,a2_sa",
                        help="Comma-separated pose variants in launch order")
    args = parser.parse_args()
    variants = args.variants.split(",")
    if len(variants) != len(set(variants)) or any(not re.fullmatch(r"[a-z0-9_]+", v) for v in variants):
        parser.error("Expected unique comma-separated variant names")
    root = Path(__file__).resolve().parents[1]
    jobs = []
    for variant in variants:
        config = root / "configs" / f"v1_fpn_fast_{variant}_s42_3090.json"
        if not config.is_file():
            parser.error(f"Missing config: {config}")
        settings = json.loads(config.read_text(encoding="utf-8"))
        output = Path(settings["training"]["output_dir"])
        logs = output.parent / "_logs"
        if args.demo:
            if Path(args.demo).name != args.demo or args.demo in (".", ".."):
                parser.error("--demo expects a directory name")
            output = output.parent / args.demo / output.name
        if output.exists() and any(output.iterdir()):
            parser.error(f"Training output already contains files: {output}")
        command = [sys.executable, "-u", "-m", "b1_uniattn.train",
                   "--config", str(config), "--output", str(output), "--below-normal"]
        if args.demo:
            command.extend(["--stop-epoch", "1"])
        log_name = f"{args.demo}_{output.name}" if args.demo else output.name
        jobs.append((variant, command, output, logs / f"{log_name}.log" if args.parallel_pairs else None))

    group_size = 2 if args.parallel_pairs else 1
    for i in range(0, len(jobs), group_size):
        run_group(jobs[i:i + group_size], root)


if __name__ == "__main__":
    main()
