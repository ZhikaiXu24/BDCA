import argparse
from pathlib import Path

import yaml

from .pipeline import batch
from .refine import CHOICES, MODES, Settings


def main():
    p = argparse.ArgumentParser(description="G1 Motion Adapt | offline GRIT and MuJoCo comparison")
    p.add_argument("source", type=Path, help="Y-up BVH or GRIT 50 Hz reference NPZ")
    p.add_argument("out", type=Path, help="New destination directory")
    p.add_argument(
        "--preset", type=Path, help="YAML map of names to Settings, overrides mode and event flags"
    )
    p.add_argument("--mode", choices=MODES, default="medium")
    for key in ("turning", "jumping", "high-kick", "deep-squat"):
        p.add_argument("--" + key, choices=CHOICES, default="auto")
    p.add_argument("--method", choices=["direct", "guided"], default="guided")
    p.add_argument(
        "--no-passthrough",
        action="store_true",
        help="Keep edited file for inspection even if no net gain",
    )
    p.add_argument("--ik", choices=["upstream", "frames", "lengths"], default="frames")
    p.add_argument("--profile", choices=["auto", "nokov", "lafan1"], default="auto")
    p.add_argument("--height", type=float, default=1.75)
    p.add_argument(
        "--scale", type=float, help="BVH position unit multiplier, defaults to inference"
    )
    a = p.parse_args()
    if a.preset:
        profiles = {k: Settings(**v) for k, v in yaml.safe_load(a.preset.read_text()).items()}
    else:
        profiles = {a.mode: Settings(a.mode, a.turning, a.jumping, a.high_kick, a.deep_squat)}
    idx = batch(
        a.source,
        a.out,
        profiles,
        a.method,
        not a.no_passthrough,
        ik=a.ik,
        profile=a.profile,
        height=a.height,
        scale=a.scale,
    )
    from .readout import make_report

    make_report(a.out, a.out / "review")
    print("See", a.out / "review/summary.md", "and index.json. Simulation only.")
    if any(not row["complete"] or row.get("flags") for k, row in idx.items() if k != "raw"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
