"""Optional nominal, substep-aware correction. Never replace the main recommendation.

For a single run, a raw/seed/selected index can be used with paired.py --showcase.
For a validate.py split the output manifest lists only seed violations for follow-up
paired.py --validation. decisions.json contains every file, including unchanged ones.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil
import numpy as np
from margin import read_log
from g1adapt.decision import concerns, evaluate
from g1adapt.margin import export_local, reserve_margin
from g1adapt.metrics import edit_metrics, motion
from g1adapt.model import read_motion, report
from g1adapt.pipeline import sha, version
from g1adapt.refine import Settings
from g1adapt.sim import run
from g1adapt.substeps import audit


def load(f):
    return json.loads(f.read_text())


def valid(test, baseline, seed, cfg, delta):
    problems = concerns(test, baseline, cfg)
    if not test["sim"]["complete"] or "rmse_rad" not in test["execution"]:
        return problems
    if not test["outcome"]["upright_at_end"]:
        problems.append("not_upright")
    for k, tolerance in dict(
        tilt_peak_deg=3.0, drift_peak_m=0.20, rmse_rad=0.01, orig_kp_cm=0.25
    ).items():
        if test["execution"][k] > seed["execution"][k] + tolerance:
            problems.append("degraded_" + k)
    if delta > 0.50:
        problems.append("large_edit")
    if (
        cfg.turning == "preserve"
        and seed["outcome"]["executed_turns"]
        and not test["outcome"]["executed_turns"]
    ):
        problems.append("lost_turn")
    return problems


def select(items):
    base = items["seed"]["audit"]
    if base["peak_excess_deg"] <= 0:
        return "seed"
    ok = [
        k
        for k, v in items.items()
        if k != "seed"
        and not v["flags"]
        and v["audit"]["peak_excess_deg"] < base["peak_excess_deg"] - 1e-5
        and v["audit"]["incl_transition_peak_excess_deg"]
        <= base["incl_transition_peak_excess_deg"]
        and v["audit"]["excess_time_any_s"] <= base["excess_time_any_s"]
    ]
    if not ok:
        return "seed"
    return min(
        ok,
        key=lambda k: (
            items[k]["audit"]["peak_excess_deg"],
            items[k]["audit"]["excess_time_any_s"],
            items[k]["delta_cm"],
        ),
    )


def fix(args):
    label, raw, raw_trace, folder, out, batch = args
    comparison = load(folder / "comparison.json")
    seed = folder / "selected.npz"
    old = next(i for i in comparison["candidates"] if i["name"] == comparison["selected"])
    base = comparison["candidates"][0]
    path = raw_trace if old["name"] == "raw" else folder / old["name"]
    h = sha(seed)
    if not (
        sha(raw) == comparison["baseline_sha256"] == base["sim"]["input_sha256"]
        and old["sim"]["input_sha256"] == comparison["selected_sha256"] == h
    ):
        raise ValueError("Hash mismatch " + label)
    with np.load(path / "rollout.npz") as data:
        initial = audit(dict(data), old["sim"])
    eligible = bool(
        initial["peak_excess_deg"] > 0
        and old["sim"]["complete"]
        and not old["flags"]
        and comparison["status"] not in ("threshold_crossed", "manual_review")
    )
    row = dict(
        eligible=eligible,
        status=comparison["status"],
        selected="seed",
        source=label,
        baseline_sha256=sha(raw),
        seed_sha256=h,
        selected_sha256=h,
        seed_audit=initial,
        selected_audit=initial,
    )
    if batch and not eligible:
        return row
    out.mkdir(exist_ok=False, parents=True)
    tests = {"seed": dict(audit=initial, delta_cm=0.0, flags=old["flags"], evaluation=old)}
    if eligible:
        q = read_motion(seed)
        original = read_motion(raw)
        cfg = Settings(**comparison["request"])
        with np.load(raw_trace / "rollout.npz") as z:
            reference = z["ref"][motion(z)]
        margins = read_log((path, h))
        seen = {h}
        for n in (1, 2, 3):
            name = f"reserve{n}"
            proposal = out / (name + ".npz")
            new, _ = reserve_margin(q, margins, n / 100)
            export_local(seed, proposal, new)
            hn = sha(proposal)
            if hn in seen:
                proposal.unlink()
                continue
            seen.add(hn)
            sim, trace = run(proposal, out / name, quiet=True)
            for k in ["onnx_sha256", "mujoco", "delay_ticks", "payload_kg", "friction_scale"]:
                if sim[k] != old["sim"][k]:
                    raise ValueError("Inconsistent simulation " + k)
            loaded = read_motion(proposal)
            actual = evaluate(name, sim, trace, reference, original, loaded)
            delta = edit_metrics(q, loaded)["edit_cm"]
            flags = valid(actual, base, old, cfg, delta)
            ticks = audit(trace, sim)
            tests[name] = dict(audit=ticks, delta_cm=delta, flags=flags, evaluation=actual)
    name = select(tests)
    selected = seed if name == "seed" else out / (name + ".npz")
    shutil.copyfile(selected, out / "selected.npz")
    row.update(
        selected=name,
        selected_sha256=sha(selected),
        selected_audit=tests[name]["audit"],
        delta_cm=tests[name]["delta_cm"],
    )

    def item(f):
        return dict(path=os.path.relpath(f.resolve(), out.resolve()), sha256=sha(f))

    report(
        out / "index.json",
        dict(raw=item(raw), seed=item(seed), limited=item(out / "selected.npz")),
    )
    report(
        out / "comparison.json",
        dict(
            **row, trials=tests, source_comparison=folder / "comparison.json", revision=version()
        ),
    )
    print(
        label,
        name,
        round(initial["peak_excess_deg"], 4),
        "->",
        round(row["selected_audit"]["peak_excess_deg"], 4),
        flush=True,
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", default="medium")
    p.add_argument(
        "--validation-data", type=Path, help="Original files for a validate.py split, speed=1"
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    if a.validation_data:
        meta = load(a.root / "run.json")
        if meta["speed"] != 1.0:
            raise ValueError("Use unscaled validation inputs")
        jobs = []
        for file, h in meta["inputs"].items():
            k = Path(file).stem
            raw = a.validation_data / file
            if sha(raw) != h:
                raise ValueError("Original has changed")
            jobs.append((k, raw, a.root / k / "raw", a.root / k, a.out / k, True))
        a.out.mkdir(parents=True)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(fix, jobs))
        meta.update(
            revision=version(),
            all_source=a.root,
            inputs={r["source"] + ".npz": r["baseline_sha256"] for r in rows if r["eligible"]},
        )
        report(a.out / "run.json", meta)
    else:
        idx = load(a.root / "index.json")
        if a.profile == "raw" or a.profile not in idx:
            p.error("Choose a non-raw profile from index.json")
        rows = [
            fix(
                (
                    a.profile,
                    a.root / idx["raw"]["path"],
                    a.root / "raw",
                    a.root / a.profile,
                    a.out,
                    False,
                )
            )
        ]
    report(a.out / "decisions.json", rows)
    print(
        "Inputs",
        len(rows),
        "eligible",
        sum(x["eligible"] for x in rows),
        "changed",
        sum(x["selected"] != "seed" for x in rows),
    )
    print("Post-hoc simulation candidate only. Check unseen conditions before use.")


if __name__ == "__main__":
    main()
