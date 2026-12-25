"""Fit optional experimental candidates to an existing 7-condition simulation suite."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import numpy as np
from g1adapt.substeps import reconstruct
from g1adapt.margin import reserve_margin, export_local
from g1adapt.model import NAMES, read_motion, report
from g1adapt.metrics import edit_metrics
from g1adapt.pipeline import sha, version


def read_log(pair):
    p, expected = pair
    stats = json.loads((p / "summary.json").read_text())
    if stats["input_sha256"] != expected or not stats["complete"]:
        raise ValueError(f"Need a completed, matched seed {p}")
    with np.load(p / "rollout.npz") as f:
        z = dict(f)
    m, q, _ = reconstruct(z, stats)
    low, high = m.jnt_range[1:].T
    n = int(z["n"])
    a = int(z["prefix"])
    ticks = z["ctrl"].shape[1]
    x = q[a * ticks : (a + n) * ticks, 7:]
    c = np.minimum(x - low, high - x)
    return c.reshape(n, ticks, 29).min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("fit", type=Path, help="paired.py result folder with completed seed runs")
    ap.add_argument("out", type=Path)
    ap.add_argument("--profile", default="medium")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    idx = json.loads((args.run / "index.json").read_text())
    source = args.run / idx[args.profile]["path"]
    raw = args.run / idx["raw"]["path"]
    h = sha(source)
    if h != idx[args.profile]["sha256"] or sha(raw) != idx["raw"]["sha256"]:
        raise ValueError("Input changed")
    tasks = json.loads((args.fit / "run.json").read_text())["jobs"]
    cases = [j["condition"] for j in tasks if j["profile"] == args.profile]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("No unique matching fit cases")
    args.out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        closest = np.minimum.reduce(
            list(pool.map(read_log, [(args.fit / c / args.profile, h) for c in cases]))
        )
    q = read_motion(source)
    orig = read_motion(raw)
    result = {}
    metrics = {}
    for name, path in [("raw", raw), ("seed", source)]:
        copy = args.out / (name + ".npz")
        shutil.copyfile(path, copy)
        result[name] = dict(path=copy.name, sha256=sha(copy))
    for n in [1, 2, 3]:
        tag = f"reserve{n}"
        new, w = reserve_margin(q, closest, n / 100)
        path = args.out / (tag + ".npz")
        export_local(source, path, new)
        result[tag] = dict(path=path.name, sha256=sha(path))
        metrics[tag] = dict(
            versus_seed=edit_metrics(q, new),
            versus_raw=edit_metrics(orig, new),
            max_weights=dict(zip(NAMES, w.max(0))),
        )
        print(tag, metrics[tag]["versus_seed"]["edit_cm"], flush=True)
    report(args.out / "index.json", result)
    report(
        args.out / "fit.json",
        dict(
            source=args.run,
            reference=args.profile,
            suite=args.fit,
            cases=cases,
            version=version(),
            metrics=metrics,
        ),
    )


if __name__ == "__main__":
    main()
