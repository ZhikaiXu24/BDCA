"""Run a complete locked split. Reports unfiltered seed and final guarded pipeline."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from bench import speedup

from g1adapt.model import export, read_motion, report
from g1adapt.pipeline import sha, solve, version
from g1adapt.refine import Settings


def one(job):
    src, out, speed, mode = job
    name = src.stem
    root = out / name
    if speed != 1:
        q = speedup(read_motion(src), speed)
        src = out / "fast_inputs" / src.name
        export(src, q)
    d = solve(src, root, Settings(mode=mode))
    items = {r["name"]: r for r in d["candidates"]}
    raw = items["raw"]
    chosen = items[d["selected"]]
    row = dict(
        clip=name,
        method=d["selected"],
        status=d["status"],
        attempts=len(items) - 1,
        seconds=raw["sim"]["duration"],
        speed=speed,
    )
    for label, why in [("raw", "raw"), ("direct", "geometry"), ("final", d["selected"])]:
        item = items[why]
        sub = {**item["change"], **item["execution"], **item["outcome"], **item["sim"]}
        for k, v in sub.items():
            if not isinstance(v, (str, list, tuple, dict)):
                row[label + "_" + k] = v
    for k, v in d["paired"].items():
        for key, value in v.items():
            row["pair_" + k + "_" + key] = value
    print(
        name,
        raw["sim"]["first_fall_s"],
        chosen["sim"]["first_fall_s"],
        d["status"],
        d["selected"],
        round(raw["sim"]["tilt_max_deg"], 1),
        round(chosen["sim"]["tilt_max_deg"], 1),
        flush=True,
    )
    report(root / "row.json", row)
    return row


def save(out, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)

    def overview(tag):
        ok = lambda r: r[tag + "_complete"]
        return dict(
            completed=sum(ok(r) for r in rows),
            failures=[r["clip"] for r in rows if not ok(r)],
            upright_at_end=sum(r[tag + "_upright_at_end"] for r in rows),
        )

    full = [r for r in rows if r["raw_complete"] and r["final_complete"]]
    outdata = dict(
        total=len(rows),
        duration=sum(r["seconds"] for r in rows),
        passed_through=sum(r["method"] == "raw" for r in rows),
        common_complete=len(full),
        **{tag: overview(tag) for tag in ["raw", "direct", "final"]},
    )
    if full:
        stats = {}
        for k in (
            "tilt_peak_deg",
            "tilt_p95_deg",
            "tilt_gt25_s",
            "rmse_rad",
            "orig_rmse_rad",
            "orig_kp_cm",
            "own_kp_cm",
            "orig_corr",
            "drift_peak_m",
            "orig_xy_peak_m",
            "jerk_mean",
            "self_contact_s",
            "saturation_pct",
            "foot_slip_mps",
            "energy_proxy",
            "flight_s",
            "q_step_max_deg",
            "pose_corr",
            "edit_cm",
            "spread_ratio",
        ):
            data = np.array(
                [
                    [r[tag + "_" + k] for tag in ("raw", "final")]
                    for r in full
                    if all(r[tag + "_" + k] is not None for tag in ("raw", "final"))
                ]
            )
            if not len(data):
                continue
            delta = data[:, 1] - data[:, 0]
            stats[k] = dict(
                mean=np.mean(data, 0),
                median=np.median(data, 0),
                n=len(data),
                lower=int(sum(delta < -1e-7)),
                higher=int(sum(delta > 1e-7)),
            )
        outdata["paired_full"] = stats
    print({k: v for k, v in outdata.items() if k != "paired_full"})
    report(out / "summary.json", outdata)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("sources", type=Path, nargs="+")
    a.add_argument("--mode", default="medium")
    a.add_argument("--speed", type=float, default=1.0)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--resume", action="store_true")
    args = a.parse_args()
    if len(set(p.stem for p in args.sources)) != len(args.sources):
        raise ValueError("Repeated clip name")
    args.out.mkdir(exist_ok=args.resume, parents=True)
    config = dict(
        revision=version(),
        mode=args.mode,
        speed=args.speed,
        inputs={p.name: sha(p) for p in args.sources},
    )
    manifest = args.out / "run.json"
    if args.resume:
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Refusing to merge different runs")
    else:
        report(manifest, config)
    jobs = [
        (p, args.out, args.speed, args.mode)
        for p in args.sources
        if not (args.out / p.stem / "row.json").exists()
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))
    rows = [json.loads((args.out / p.stem / "row.json").read_text()) for p in args.sources]
    save(args.out, rows)


if __name__ == "__main__":
    main()
