"""Cross-check frozen recommendations without using perturbed rollouts in selection."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from g1adapt.decision import inspect_trace, pair_measure
from g1adapt.model import ROOT, report
from g1adapt.pipeline import sha, version
from g1adapt.sim import run


def case(args):
    label, cfg, profile, orig, path, out = args
    dst = out / label / profile
    stats, z = run(path, dst, quiet=True, **cfg)
    outcome = inspect_trace(z)
    print(label, profile, stats["first_fall_s"], round(stats["tilt_max_deg"], 1), flush=True)
    return dict(profile=profile, condition=label, **stats, **outcome)


def evaluate(out, jobs, workers):
    out.mkdir(exist_ok=False, parents=True)
    report(
        out / "run.json",
        dict(
            version=version(),
            jobs=[
                dict(
                    condition=n, config=u, profile=k, original=src, reference=ref, sha256=sha(ref)
                )
                for n, u, k, src, ref, _ in jobs
            ],
        ),
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        entries = list(pool.map(case, jobs))
    rows = []
    for job, item in zip(jobs, entries):
        condition, _, profile, raw, _, _ = job
        where = out / condition
        a = dict(np.load(where / raw / "rollout.npz"))
        b = a if profile == raw else dict(np.load(where / profile / "rollout.npz"))
        pair = pair_measure(a, b)
        item["paired"] = pair
        report(where / profile / "result.json", item)
        row = {k: v for k, v in item.items() if not isinstance(v, (list, dict))}
        for group, vals in pair.items():
            row.update({group + "_" + k: v for k, v in vals.items()})
        rows.append(row)
    report(out / "summary.json", entries)
    with open(out / "results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    for c in sorted(set(r["condition"] for r in rows)):
        sub = [r for r in rows if r["condition"] == c]
        print(
            c,
            sum(int(r["complete"]) for r in sub),
            "of",
            len(sub),
            "thresholds",
            [(r["profile"], r["first_fall_s"]) for r in sub if not r["complete"]],
        )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--suite", type=Path, default=ROOT / "configs/evaluation.yaml")
    grp = a.add_mutually_exclusive_group(required=True)
    grp.add_argument("--showcase", type=Path)
    grp.add_argument("--validation", type=Path)
    grp.add_argument(
        "--events", type=Path, help="Frozen explicit substitutions from event_check.py"
    )
    a.add_argument("--data", type=Path, help="Original references for --validation or --events")
    args = a.parse_args()
    if not args.showcase and not args.data:
        a.error("--data is required with --validation and --events")
    suite = yaml.safe_load(args.suite.read_text())
    sources = {}
    if args.showcase:
        idx = json.loads((args.showcase / "index.json").read_text())
        for k, r in idx.items():
            f = args.showcase / r["path"]
            if r.get("sha256") and sha(f) != r["sha256"]:
                raise ValueError(f"Input changed {f}")
            sources[k] = ("raw", f)
    elif args.events:
        meta = json.loads((args.events / "run.json").read_text())
        for key, option in meta["records"]:
            fn = key + ".npz"
            source = args.data / fn
            check = meta["base"]["inputs"][fn]
            record = args.events / option / key / "comparison.json"
            row = json.loads(record.read_text())
            target = record.parent / "selected.npz"
            if (
                sha(source) != check
                or sha(target) != row["selected_sha256"]
                or row["baseline_sha256"] != check
                or row["request"][option] != "remove"
            ):
                raise ValueError("Input identity changed " + key)
            # Each matching clip needs one raw rollout per condition, shared across its events.
            raw = key + "__raw"
            sources[raw] = (raw, source)
            sources[key + "__" + option] = (raw, target)
    else:
        run_meta = json.loads((args.validation / "run.json").read_text())
        for file, check in run_meta["inputs"].items():
            key = Path(file).stem
            ref = args.data / file
            target = args.validation / key / "selected.npz"
            record = json.loads((target.parent / "comparison.json").read_text())
            if (
                sha(ref) != check
                or sha(target) != record["selected_sha256"]
                or record["baseline_sha256"] != check
            ):
                raise ValueError("Input identity changed " + key)
            sources[key + "__raw"] = (key + "__raw", ref)
            sources[key + "__final"] = (key + "__raw", target)
    jobs = [
        (case, cfg, k, src, f, args.out)
        for case, cfg in suite.items()
        for k, (src, f) in sources.items()
    ]
    evaluate(args.out, jobs, args.workers)


if __name__ == "__main__":
    main()
