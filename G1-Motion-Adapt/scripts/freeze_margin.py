"""Freeze an auditable set of reserve candidates BEFORE additional conditions are tested."""

import argparse
import csv
import json
import os
from pathlib import Path

from g1adapt.model import report
from g1adapt.pipeline import sha, version


def load(path):
    return json.loads(path.read_text())


def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def choose(fit, evaluation, ticks):
    spec = load(fit / "fit.json")
    ids = load(fit / "index.json")
    suite = read(evaluation / "results.csv")
    audit = read(ticks / "substeps.csv")
    observations = {}
    for name, item in ids.items():
        if name == "raw":
            continue
        path = fit / item["path"]
        a = [row for row in suite if row["profile"] == name]
        b = [row for row in audit if row["profile"] == name]
        h = sha(path)
        if (
            h != item["sha256"]
            or any(x["input_sha256"] != h for x in a)
            or any(x["source_sha256"] != h or x["exact_match"] != "True" for x in b)
            or sorted(x["condition"] for x in a) != sorted(spec["cases"])
            or sorted(x["condition"] for x in b) != sorted(spec["cases"])
        ):
            raise ValueError("Wrong evaluation or missing conditions")
        good = all(
            x["complete"] == "True"
            and x["upright_at_end"] == "True"
            and float(x["nonfoot_ground_s"]) <= 0.1
            for x in a
        )
        row = {
            "admitted": good,
            "worst_margin_deg": min(float(x["min_margin_deg"]) for x in b),
            "n_violations": sum(int(x["excess_count"]) > 0 for x in b),
            "delta_cm": 0 if name == "seed" else spec["metrics"][name]["versus_seed"]["edit_cm"],
        }
        if good:
            for k in ["tilt_peak_deg", "drift_peak_m", "rmse_rad", "orig_kp_cm"]:
                row[k] = max(float(x["adapted_" + k]) for x in a)
        observations[name] = row
    seed = observations["seed"]
    if not seed["admitted"]:
        raise ValueError("Seed does not pass the screening conditions")
    for name, r in observations.items():
        if not r["admitted"]:
            continue
        r["admitted"] = bool(
            r["n_violations"] <= seed["n_violations"]
            and r["delta_cm"] <= 0.5
            and all(
                r[k] <= seed[k] + cap
                for k, cap in [
                    ("tilt_peak_deg", 3.0),
                    ("drift_peak_m", 0.2),
                    ("rmse_rad", 0.01),
                    ("orig_kp_cm", 0.25),
                ]
            )
        )
    selected = max(
        (k for k, r in observations.items() if r["admitted"]),
        key=lambda k: (
            observations[k]["worst_margin_deg"],
            -observations[k]["n_violations"],
            -observations[k]["delta_cm"],
        ),
    )
    return spec["reference"], selected, observations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--input",
        action="append",
        nargs=3,
        type=Path,
        required=True,
        metavar=("CANDIDATES", "SUITE", "TICKS"),
    )
    args = ap.parse_args()
    cols = {}
    records = {}

    def add(label, src):
        row = dict(path=os.path.relpath(src, args.out), sha256=sha(src))
        if label in cols and (label != "raw" or row["sha256"] != cols[label]["sha256"]):
            raise ValueError("Duplicated name or inconsistent raw baseline")
        cols[label] = row

    for fit, evaluation, ticks in args.input:
        name, selected, observations = choose(fit, evaluation, ticks)
        print(name, selected, observations[selected], flush=True)
        idx = load(fit / "index.json")
        add("raw", fit / idx["raw"]["path"])
        add(name, fit / idx["seed"]["path"])
        if selected != "seed":
            add(name + "_reserve", fit / idx[selected]["path"])
        records[name] = dict(
            source=fit, eval=evaluation, ticks=ticks, choice=selected, candidates=observations
        )
    args.out.mkdir(exist_ok=False, parents=True)
    report(args.out / "decision.json", dict(revision=version(), records=records))
    report(args.out / "index.json", cols)


if __name__ == "__main__":
    main()
