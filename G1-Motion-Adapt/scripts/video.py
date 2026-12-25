"""Make honest reference and execution comparisons for any completed run, no fixed time cuts."""

import argparse
import json
from pathlib import Path
import tempfile

from g1adapt.pipeline import sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", help="Profile from index.json, defaults to first variant")
    p.add_argument("--fps", type=int, choices=(25, 50), default=50)
    p.add_argument("--angle", type=float, default=-12.0)
    p.add_argument("--kind", choices=("both", "actual", "reference"), default="both")
    p.add_argument("--thumbnail", type=float, help="Produce stills at this dance time (seconds)")
    args = p.parse_args()
    root = args.run
    idx = json.loads((root / "index.json").read_text())
    key = args.profile or next(k for k in idx if k != "raw")
    if key not in idx or key == "raw":
        p.error("Select a valid non-baseline profile from index.json")
    item = idx[key]
    label = {"light": "轻度", "medium": "中等", "strong": "高强度"}
    mode = item["effective"]["mode"] if item["effective"] else None
    right = label[mode] + "优化" if mode else "沿用原动作"
    if mode:
        labels = {
            "turning": ("保留转身", "转身减半", "替换转身"),
            "jumping": ("保留跳跃", "减小跳跃", "踏步替代"),
            "high_kick": ("保留抬腿", "减少抬腿", "低抬腿"),
            "deep_squat": ("保留下蹲", "减小下蹲", "浅蹲"),
        }
        strategies = ["preserve", "reduce", "remove"]
        actions = [
            text[strategies.index(item["effective"][feature])]
            for feature, text in labels.items()
            if item["effective"][feature] != "auto"
        ]
        if actions:
            right += " · " + ("、".join(actions) if len(actions) <= 2 else "多项自定义")
    if item.get("flags") or not item["complete"]:
        right += " · 待复核"
    if mode and mode != item["settings"]["mode"]:
        right += " · 降档"
    traces = {}
    for alias, row in (("raw", idx["raw"]), ("medium", item)):
        ref = root / row["path"]
        t = root / row["trace"]
        h = sha(ref)
        if (
            row.get("sha256", h) != h
            or json.loads((t.parent / "summary.json").read_text())["input_sha256"] != h
        ):
            raise ValueError("Reference does not match simulation")
        traces[alias] = t
    from render import make
    from pack_view import build, pack

    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps({key: item}, indent=2) + "\n")
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        cache = Path(tmp)
        tree = build(cache / "g1_mesh.npz", 0.68)
        data = cache / "run.npz"
        pack(data, tree, traces, transitions=True)
        for kind in ["actual", "reference"] if args.kind == "both" else [args.kind]:
            labels = (
                ["原始动作", right] if kind == "actual" else ["重定向原始参考", right + "参考"]
            )
            make(
                cache,
                [data],
                kind,
                args.out / (kind + ".mp4"),
                args.fps,
                args.thumbnail,
                labels=labels,
                angle=args.angle,
            )


if __name__ == "__main__":
    main()
