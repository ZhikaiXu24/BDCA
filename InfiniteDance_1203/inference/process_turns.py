"""Reduce large turns in an existing InfiniteDance motion and render the result."""
import argparse
from pathlib import Path
import json

import numpy as np

from inference.render_quality import render
from inference.turn_events import RETAINED_TURN_DEG, TURN_THRESHOLD_DEG, edit_turns


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("source", type=Path, help="Raw result directory from inference/run.sh")
    parser.add_argument("--output", type=Path, required=True, help="New result directory for the processed motion")
    parser.add_argument("--turn-threshold", type=float, default=TURN_THRESHOLD_DEG,
                        help="Detect sustained turns from this angle in degrees")
    parser.add_argument("--retained-turn", type=float, default=RETAINED_TURN_DEG,
                        help="Heading change retained in each detected turn, in degrees")
    args = parser.parse_args()
    if not 0 <= args.retained_turn < args.turn_threshold < float("inf"):
        parser.error("retained-turn must be nonnegative and below a finite turn-threshold")

    source = args.source.resolve()
    metrics = json.loads((source / "metrics.json").read_text())
    if metrics.get("no_turn"):
        parser.error("source must contain the original, unedited inference motion")
    joints = np.load(source / "motion/joints.npy")
    features = np.load(source / "motion/features_264.npy")
    fps = metrics["fps"]
    joints, contacts, report = edit_turns(joints, features, fps, args.turn_threshold, args.retained_turn)

    output = args.output
    output.mkdir(parents=True)
    (output / "motion").mkdir()
    (output / "video").mkdir()
    np.save(output / "motion/joints.npy", joints)
    np.save(output / "motion/foot_contacts.npy", contacts)
    metrics.update(source_result=str(source), turn_processing=report)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (output / "turn_report.json").write_text(json.dumps(report, indent=2) + "\n")
    render(joints, Path(metrics["audio_file"]), output / "video/dance.mp4", fps, "Large-turn editing")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
