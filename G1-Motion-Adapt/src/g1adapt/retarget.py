"""BVH hierarchy and resampling -> unmodified upstream GMR IK -> GRIT export.

Input conventions: metric scale inferred from rest-leg length. Right-handed
Y-up. Nokov (+Z forward, +X left) or LaFAN skeleton as in the GMR tables.
"""

import argparse
import hashlib
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .model import FPS, GMR, NAMES, export, fkmodel, report, soles, yaw


def _gmr_class():
    # Import only the upstream IK submodule, skip optional Torch/OpenCV GUI imports.
    path = GMR / "general_motion_retargeting"
    if not (path / "motion_retarget.py").is_file():
        raise FileNotFoundError(f"Missing GMR checkout: {path}")
    pkg = types.ModuleType("_g1_gmr")
    pkg.__path__ = [str(path)]
    sys.modules["_g1_gmr"] = pkg
    from _g1_gmr.motion_retarget import GeneralMotionRetargeting

    return GeneralMotionRetargeting


def parse_bvh(path, profile="auto", scale=None):
    content = Path(path).read_text("utf-8-sig")
    head, body = re.split(r"(?m)^\s*MOTION\s*$", content, maxsplit=1)
    names = []
    par = []
    stack = []
    offsets = []
    channels = []
    nc = 0
    for line in head.replace("{", "\n{\n").replace("}", "\n}\n").splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT", "End"):
            names.append(w[1].split(":")[-1] if w[0] != "End" else names[stack[-1]] + "_tip")
            par.append(stack[-1] if stack else -1)
            channels.append([])
        elif w[0] == "{":
            stack.append(len(names) - 1)
        elif w[0] == "}":
            stack.pop()
        elif w[0] == "OFFSET":
            offsets.append(np.asarray(w[1:4], float))
        elif w[0] == "CHANNELS":
            for axis in w[2:]:
                channels[-1].append((axis, nc))
                nc += 1
    if stack or len(names) != len(set(names)) or len(offsets) != len(names):
        raise ValueError("Invalid hierarchy or names")
    h, dt, b = body.strip().split("\n", 2)
    n = int(h.split()[-1])
    dt = float(dt.split()[-1])
    if n < 2 or not 0 < dt < 1 or round(n * dt * FPS) < 2:
        raise ValueError("Invalid BVH sampling")
    a = np.fromstring(b, sep=" ").reshape(n, nc)
    if not np.isfinite(a).all():
        raise ValueError("Invalid BVH motion")
    if profile == "auto":
        profile = "nokov" if "LeftToeBase" in names else "lafan1"
    toe = "ToeBase" if profile == "nokov" else "Toe"
    # Some two-segment torsos use Spine1 as the parent of both shoulders.
    torso_alias = None
    if (
        profile == "nokov"
        and "Spine2" not in names
        and "Spine1" in names
        and all(
            side + "Shoulder" in names and names[par[names.index(side + "Shoulder")]] == "Spine1"
            for side in ("Left", "Right")
        )
    ):
        names[names.index("Spine1")] = "Spine2"
        torso_alias = "Spine1"
    required = ["Hips", "Spine2"] + [
        side + k
        for k in ("UpLeg", "Leg", "Foot", toe, "Arm", "ForeArm", "Hand")
        for side in ("Left", "Right")
    ]
    missing = set(required) - set(names)
    if missing:
        raise ValueError(f"Unsupported BVH skeleton. Missing {sorted(missing)}")
    length = sum(np.linalg.norm(offsets[names.index("Left" + s)]) for s in ("Leg", "Foot"))
    if scale is None:
        scale = min([1.0, 0.1, 0.01, 0.001], key=lambda s: abs(length * s - 0.8))
    if not 0.45 < length * scale < 1.25:
        raise ValueError("Verify skeleton scale")
    src = np.arange(n) * dt
    dst = np.minimum(np.arange(round(n * dt * FPS)) / FPS, src[-1])
    # Interpolate local rotations before forward kinematics. Prevent Euler wrap artifacts.
    g_rot = []
    g_pos = []
    axis = R.from_euler("x", 90, degrees=True)
    for i, chs in enumerate(channels):
        idx = [j for a1, j in chs if a1.lower().endswith("rotation")]
        order = "".join(a1[0].upper() for a1, j in chs if j in idx)
        if idx:
            if len(idx) != 3:
                raise ValueError("Need three Euler channels")
            local = Slerp(src, R.from_euler(order, a[:, idx], degrees=True))(dst)
        else:
            local = R.identity(len(dst))
        t = np.tile(offsets[i], (len(dst), 1))
        for a1, j in chs:
            if a1.lower().endswith("position"):
                t[:, "XYZ".index(a1[0].upper())] = np.interp(dst, src, a[:, j])
        t *= scale
        if not i:
            g_rot.append(axis * local)
            g_pos.append(axis.apply(t))
        else:
            p = par[i]
            g_rot.append(g_rot[p] * local)
            g_pos.append(g_pos[p] + g_rot[p].apply(t))
    positions = dict(zip(names, g_pos))
    rotations = dict(zip(names, [x.as_quat(scalar_first=True) for x in g_rot]))
    for side in ("Left", "Right"):
        positions[side + "FootMod"] = positions[side + "Foot"]
        rotations[side + "FootMod"] = rotations[side + toe]
    meta = dict(
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        frames=n,
        dt=dt,
        source_hz=1 / dt,
        profile=profile,
        torso_alias=torso_alias,
        scale=scale,
        leg_m=length * scale,
        target_frames=len(dst),
    )
    return positions, rotations, meta


def calibrate(g, mode):
    """Geometric correspondence only. No risk-dependent edits or temporal filtering."""
    if mode == "upstream":
        return
    # A high shoulder orientation weight relative to the pelvis can rotate the
    # whole character when the shoulder reaches a joint limit. Track proximal
    # rotations, wrist and elbow positions instead. GMR still solves both stages.
    for tasks in (g.human_body_to_task1, g.human_body_to_task2):
        for k, task in tasks.items():
            if k == "Hips":
                weights = (80, 24)
            elif k == "Spine2":
                weights = (0, 19)
            elif k.endswith("FootMod"):
                weights = (95, 10)
            elif k.endswith("Leg"):
                weights = (6, 6)
            elif k.endswith("ForeArm"):
                weights = (34, 3.0)
            elif k.endswith("Arm"):
                weights = (0, 4.0)
            elif k.endswith("Hand"):
                weights = (42, 1.7)
            else:
                continue
            task.set_position_cost(weights[0])
            task.set_orientation_cost(weights[1])


def fit_lengths(p, g):
    # Retain shoulder girdle movement, use robot link lengths for elbow/wrist.
    # Scale horizontal root travel consistently with leg length.
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-6)

    lengths = []
    for side in ("Left", "Right"):
        a, b, c = [p[side + s] for s in ["UpLeg", "Leg", "Foot"]]
        lengths.append(np.median(np.linalg.norm(b - a, axis=1) + np.linalg.norm(c - b, axis=1)))
    foot_scale = 0.695 / np.mean(lengths)
    for k in g.human_scale_table:
        if k.endswith(("Leg", "FootMod")) or k == "Hips":
            g.human_scale_table[k] = foot_scale
    for side in ("Left", "Right"):
        a, b, c = [p[side + s] for s in ["Arm", "ForeArm", "Hand"]]
        elbow = a + 0.19 / g.human_scale_table[side + "Arm"] * unit(b - a)
        wrist = elbow + 0.19 / g.human_scale_table[side + "Arm"] * unit(c - b)
        p[side + "ForeArm"] = elbow
        p[side + "Hand"] = wrist


def retarget(source, target, profile="auto", height=1.75, scale=None, ik="frames"):
    p, r, meta = parse_bvh(source, profile, scale)
    meta["gmr_height"] = height
    print(meta, flush=True)
    g = _gmr_class()(
        src_human="bvh_" + meta["profile"],
        tgt_robot="unitree_g1",
        actual_human_height=height,
        verbose=False,
    )
    calibrate(g, ik)
    if ik == "lengths":
        fit_lengths(p, g)
    meta["ik"] = ik
    order = [g.model.joint(n).qposadr.item() for n in NAMES]
    rows = []
    start = time.perf_counter()
    for i in range(meta["target_frames"]):
        obs = {k: [p[k][i], r[k][i]] for k in g.human_scale_table}
        q = g.retarget(obs)
        rows.append(np.r_[q[:7], q[order]])
        if i % 500 == 0:
            print(
                "IK",
                i,
                "elapsed",
                round(time.perf_counter() - start, 1),
                rows[-1].round(2),
                flush=True,
            )
    q = np.array(rows)
    # One fixed translation for the whole clip. Per-frame foot grounding would erase jumps.
    feet = soles(q).min(axis=1)
    dz = -np.median(feet)
    q[:, 2] += dz
    q[:, :2] -= q[:1, :2].copy()
    m = fkmodel()
    excess = np.maximum(m.jnt_range[1:, 0] - q[:, 7:], q[:, 7:] - m.jnt_range[1:, 1])
    meta.update(
        floor_offset_m=dz,
        sole_m_quantiles=np.percentile(feet + dz, [0, 5, 50, 95, 100]),
        min_pelvis_m=q[:, 2].min(),
        max_pelvis_m=q[:, 2].max(),
        min_yaw_deg=np.rad2deg(yaw(q)).min(),
        max_yaw_deg=np.rad2deg(yaw(q)).max(),
        max_joint_step_rad=np.abs(np.diff(q[:, 7:], axis=0)).max(),
        limit_violation_rad=excess.max().clip(min=0),
    )
    print(meta, flush=True)
    export(target, q)
    report(Path(target).with_suffix(".ik.json"), meta)
    return q


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("target", type=Path)
    ap.add_argument("--profile", choices=["auto", "nokov", "lafan1"], default="auto")
    ap.add_argument("--ik", choices=["upstream", "frames", "lengths"], default="frames")
    ap.add_argument("--height", type=float, default=1.75, help="GMR assumption, meters")
    ap.add_argument("--scale", type=float, default=None)
    retarget(**vars(ap.parse_args()))
