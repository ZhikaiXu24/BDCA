"""Run the documented sample set sequentially on one GPU."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "generate", "full"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--sample")
    args = parser.parse_args()
    run = args.run.resolve()
    logs = run / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "inputs/clips_manifest.json").read_text())
    rows = [row for row in manifest if row["selected"] and
            (not args.sample or args.sample == row["sample"])]
    if not rows:
        raise ValueError("No benchmark sample matched")
    for row in rows:
        sample = row["sample"]
        target = run / "samples" / sample
        metrics = target / "metrics.json"
        status = json.loads(metrics.read_text()).get("status") if metrics.exists() else None
        if status == "complete" or (status == "prepared" and args.phase == "prepare"):
            continue
        command = [str(ROOT / "inference/run.sh"), str(ROOT / row["audio"]), "--output", str(target)]
        if args.phase == "prepare":
            command.append("--prepare-only")
        elif args.phase == "generate":
            if status != "prepared":
                raise RuntimeError(f"Prepare {sample} before running generation ({status})")
            command.append("--continue-prepared")
        if target.exists() and args.phase != "generate":
            previous = run / "attempts" / (sample + "_" + datetime.now().strftime("%H%M%S_%f"))
            previous.parent.mkdir(parents=True, exist_ok=True)
            target.rename(previous)
        print(f"{args.phase}: {sample}", flush=True)
        with (logs / f"{sample}.log").open("ab") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()

