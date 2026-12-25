"""200 Hz joint-limit audit of run.sh outputs or paired.py suites. Requires original runtime."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from g1adapt.model import report
from g1adapt.pipeline import sha, version
from g1adapt.substeps import audit


def one(item):
    key, label, path, expected = item
    s = json.loads((path.parent / "summary.json").read_text())
    if s["input_sha256"] != expected:
        raise ValueError("Wrong reference for " + str(path))
    with np.load(path, allow_pickle=False) as z:
        row = audit(dict(z), s)
    print(key, label, "200 Hz", round(row["peak_excess_deg"], 4), flush=True)
    return dict(condition=key, profile=label, source_sha256=expected, **row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path, help="Output directory of run.sh, paired.py or validate.py")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    audit_run(args.run, args.out, args.workers)


def validation_inputs(root, run):
    for file, original in run["inputs"].items():
        folder = root / Path(file).stem
        entry = json.loads((folder / "comparison.json").read_text())
        h = entry["baseline_sha256"]
        if run["speed"] != 1.0:
            original = sha(root / "fast_inputs" / file)
        if original != h or sha(folder / "selected.npz") != entry["selected_sha256"]:
            raise ValueError("Invalid validation record for " + file)
        for label, name, digest in [
            ("raw", "raw", h),
            ("final", entry["selected"], entry["selected_sha256"]),
        ]:
            yield ("nominal", folder.name + "__" + label, folder / name / "rollout.npz", digest)


def audit_run(root, out, workers):
    inputs = []
    if (root / "index.json").exists():
        for k, item in json.loads((root / "index.json").read_text()).items():
            h = sha(root / item["path"])
            if item.get("sha256", h) != h:
                raise ValueError(k + " reference was modified")
            inputs.append(("nominal", k, root / item["trace"], h))
    else:
        run = json.loads((root / "run.json").read_text())
        if "inputs" in run:
            inputs.extend(validation_inputs(root, run))
        else:
            for j in run["jobs"]:
                c, k = j["condition"], j["profile"]
                inputs.append((c, k, root / c / k / "rollout.npz", j["sha256"]))
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, inputs))
    report(out / "audit.json", dict(revision=version(), source=root, results=rows))
    with (out / "substeps.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
