"""Run with the optional g1-motion-adapt environment. No device or network IO."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from g1adapt.metrics import measure, motion
from g1adapt.model import FPS, NAMES, export
from g1adapt.sim import run, tilt
from g1adapt.substeps import reconstruct

from g1_motion.robot import robot
from g1_motion.sampling import resample

# delay in 200 Hz ticks, tangential friction multiplier, added torso mass in kg.
NOMINAL = {"nominal": (1, 1.0, 0.0)}
STRESS = {
    **NOMINAL,
    "zero": (0, 1.0, 0.0),
    "late": (3, 1.0, 0.0),
    "slippery": (1, 0.8, 0.0),
    "grip": (1, 1.2, 0.0),
}
HOLDOUT = {
    "late_low": (3, 0.85, 0.0),
    "delay_load": (2, 1.1, 0.4),
    "early_load": (0, 0.9, 0.6),
}
# A slip or toe catch can be missed by changing one factor at a time.
FULL = {
    **STRESS,
    **HOLDOUT,
    "no_delay_low": (0, 0.8, 0.0),
    "no_delay_grip": (0, 1.2, 0.0),
    "late_slip": (3, 0.8, 0.0),
    "late_grip": (3, 1.2, 0.0),
}


@lru_cache(maxsize=1)
def proxy():
    """The tracking XML disables palm collisions. Use the editor's G1 as a second model."""
    return robot()


def geometry(q, hz, prefix):
    """Replay states at physics rate without changing the controller or dynamics."""
    model = proxy()
    data = mujoco.MjData(model)
    count = 0
    peak = 0.0
    pair = []
    first = None
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        hit = False
        for c in data.contact:
            a, b = model.geom_bodyid[c.geom]
            if min(a, b) == 0 or c.dist >= 0:
                continue
            hit = True
            if -c.dist > peak:
                peak = -c.dist
                pair = [model.body(int(k)).name for k in (a, b)]
        if hit:
            if first is None:
                first = (i + 1) / hz - prefix
            count += 1
    return {
        "geometry_ms": count * 1000 / hz,
        "geometry_first_s": first,
        "geometry_mm": 1000 * peak,
        "geometry_pair": pair,
    }


def evaluate(path, name, condition):
    """Use the actual closed-loop states, including the lead-in and final hold."""
    delay, friction, payload = condition
    summary, trace = run(path, delay=delay, friction=friction, payload=payload)
    model, q, v = reconstruct(trace, summary)
    hz = round(1 / model.opt.timestep)
    lo, hi = model.jnt_range[1:].T
    margin = np.minimum(q[:, 7:] - lo, hi - q[:, 7:])
    i, j = np.unravel_index(margin.argmin(), margin.shape)
    contacts = trace["contacts"].reshape(-1, 4)
    s = motion(trace)
    dance = measure(trace)
    lean = tilt(q)
    pos_err = np.linalg.norm(trace["q"][:, :2] - trace["ref"][:, :2], axis=1)
    torque = abs(trace["ctrl"].reshape(-1, 29))
    saturated = torque >= model.actuator_ctrlrange[:, 1] - 1e-4
    key, axis = np.unravel_index(abs(v[:, 6:]).argmax(), v[:, 6:].shape)
    stats = {
        "condition": name,
        **geometry(q, hz, s.start / FPS),
        "delay_ms": delay * 1000 / hz,
        "friction": friction,
        "load_kg": payload,
        "complete": summary["complete"],
        "fall_s": summary["first_fall_s"],
        "steps": len(q),
        "tilt_deg": lean.max(),
        "end_tilt_deg": lean[-1],
        "min_z_m": q[:, 2].min(),
        "end_z_m": q[-1, 2],
        "limit_deg": np.degrees(max(0, -margin.min())),
        "margin_deg": np.degrees(margin.min()),
        "joint": NAMES[j],
        "joint_s": (int(i) + 1) / hz - s.start / FPS,
        "speed_joint": NAMES[axis],
        "speed_s": (int(key) + 1) / hz - s.start / FPS,
        "p99_speed_rad_s": np.percentile(abs(v[:, 6:]).max(1), 99),
        "joint_speed_rad_s": abs(v[:, 6:]).max(),
        "control_saturation_pct": 100 * saturated.mean(),
        "self_ms": 1000 * (contacts[:, 3] > 0).sum() / hz,
        "nonfoot_ms": 1000 * (contacts[:, 2] > 0).sum() / hz,
        "drift_m": pos_err.max(),
        "travel_m": np.linalg.norm(q[:, :2] - q[0, :2], axis=1).max(),
        "tracking_rad": dance.get("rmse_rad"),
        "skid_m_s": dance.get("foot_slip_mps"),
        "heading_p95_deg": dance.get("own_yaw_p95_deg"),
        "longest_flight_s": dance.get("longest_flight_s"),
    }
    return stats, trace


def prepare(path, q, names):
    if list(names) != NAMES:
        raise ValueError("Provide G1 poses in the GRIT reference order")
    export(path, resample(q, 30, FPS))


def findings(stats):
    """Offline screening criteria. These are review thresholds, not G1 specifications."""
    issues = []
    if not stats["complete"] or stats["tilt_deg"] > 30 or stats["end_tilt_deg"] > 20:
        issues.append("balance")
    if stats["limit_deg"] > 1e-5:
        issues.append("joint_limit")
    if stats["self_ms"] or stats["nonfoot_ms"]:
        issues.append("contact")
    if stats["geometry_ms"]:
        issues.append("geometry")
    if stats["drift_m"] > 1.0:
        issues.append("drift")
    if stats["tracking_rad"] is None or stats["tracking_rad"] > 0.18:
        issues.append("tracking")
    if stats["control_saturation_pct"] > 0.01:
        issues.append("saturation")
    return issues


def screen(source, output, conditions):
    """Keep the exact input, nominal execution, and a compact audit of each test."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / "grit.npz"
    with np.load(source) as z:
        if int(z["fps"].item()) != 30:
            raise ValueError("Expected 30 Hz G1 reference poses")
        prepare(path, z["qpos"], z["joint_names"])
    reports = []
    for name, condition in conditions.items():
        stats, trace = evaluate(path, name, condition)
        stats["review"] = findings(stats)
        reports.append(stats)
        if name == "nominal":
            np.savez_compressed(
                output / "execution.npz",
                **{key: trace[key] for key in ("q", "ref", "prefix", "n", "tail", "fps")},
            )
    (output / "screen.json").write_text(json.dumps(reports, indent=2) + "\n")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, help="30 Hz qpos, joint_names and fps in NPZ")
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", choices=("nominal", "stress", "full"), default="nominal")
    args = parser.parse_args()
    suites = {"nominal": NOMINAL, "stress": STRESS, "full": FULL}
    for result in screen(args.motion, args.output, suites[args.suite]):
        print(args.output, result["condition"], result["review"] or "no flags", flush=True)


if __name__ == "__main__":
    main()
