"""Batch paired benchmark. Cache only verified byte-identical baseline inputs."""

import argparse
import hashlib
import json
from g1adapt.pipeline import version
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from g1adapt.metrics import edit_metrics, measure, motion, valid_len
from g1adapt.model import export, read_motion, report
from g1adapt.refine import Settings, process
from g1adapt.sim import run


def speedup(q, factor):
    t = np.arange(len(q))
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Positive finite playback rate required")
    # Decimal frame spacings can land a few ulps beyond the last rotation.
    out = np.minimum(np.arange(0, len(q) - 1 + 0.000001, factor), t[-1])
    data = CubicSpline(t, q)(out)
    data[:, 3:7] = Slerp(t, R.from_quat(q[:, 3:7], scalar_first=True))(out).as_quat(
        scalar_first=True
    )
    return data


def baseline(path, where):
    if (where / "summary.json").is_file():
        data = json.loads((where / "summary.json").read_text())
        if data["input_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest() or (
            data["delay_ticks"],
            data["friction_scale"],
            data["payload_kg"],
        ) != (1, 1.0, 0.0):
            raise RuntimeError("Conflicting cached run")
        return data, dict(np.load(where / "rollout.npz"))
    return run(path, where, quiet=True)


def one(args):
    source, root, cached, mode, speed = args
    name = source.stem
    dest = root / name
    dest.mkdir(parents=True)
    orig = read_motion(source)
    if speed != 1:
        orig = speedup(orig, speed)
        source = dest / "fast.npz"
        export(source, orig)
    folder = cached / name / "nominal" if cached else dest / "baseline"
    rs, raw = baseline(source, folder)
    target = dest / (mode + ".npz")
    q = process(source, target, Settings(mode=mode))
    es, z = run(target, dest / mode, quiet=True)
    assert rs["onnx_sha256"] == es["onnx_sha256"] and rs["mujoco"] == es["mujoco"]
    ref = raw["ref"][motion(raw)]
    common = min(valid_len(raw), valid_len(z))
    row = dict(
        name=name,
        mode=mode,
        speed=speed,
        seconds=rs["duration"],
        change=edit_metrics(orig, q),
        raw={**rs, **measure(raw, ref, common)},
        adapted={**es, **measure(z, ref, common)},
    )
    report(dest / "metrics.json", row)
    print(
        name,
        round(row["change"]["edit_cm"], 2),
        rs["first_fall_s"],
        es["first_fall_s"],
        round(rs["tilt_max_deg"], 2),
        round(es["tilt_max_deg"], 2),
        flush=True,
    )
    return row


def compare(out, sources, cached=None, mode="medium", speed=1.0, workers=3):
    if speed <= 0 or speed != 1 and cached:
        raise ValueError("Invalid speed or cache")
    if len(set(p.stem for p in sources)) != len(sources):
        raise ValueError("Repeated stem")
    out.mkdir(parents=True, exist_ok=False)
    (out / "version.txt").write_bytes(
        (version() + "\n").encode()
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, [(p, out, cached, mode, speed) for p in sources]))
    report(out / "metrics.json", rows)
    print(
        "Full completion",
        *[sum(r[s]["complete"] for r in rows) for s in ["raw", "adapted"]],
        len(rows),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("sources", type=Path, nargs="+")
    a.add_argument("--cached", type=Path)
    a.add_argument("--mode", default="medium")
    a.add_argument("--speed", type=float, default=1.0)
    a.add_argument("--workers", type=int, default=3)
    compare(**vars(a.parse_args()))
