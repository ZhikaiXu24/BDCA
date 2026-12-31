"""Offline diagnostics. Joint-only playback does not include a balance controller."""

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from g1_motion.clearance import samples
from g1_motion.robot import ANKLES


def foot_report(model, q, stance, fps):
    """Use the same support windows on both paths, including feet above the plane."""
    sole = np.flatnonzero(
        np.isin(model.geom_bodyid, ANKLES) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    data = mujoco.MjData(model)
    height = np.empty(len(q))
    ankle = np.empty((len(q), 2, 2))
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        height[i] = np.min(data.geom_xpos[sole, 2] - model.geom_size[sole, 0])
        ankle[i] = data.xpos[ANKLES, :2]
    half = round(0.5 * fps)
    held = np.lib.stride_tricks.sliding_window_view(stance, half + 1, axis=0).all(-1)
    drift = np.linalg.norm(ankle[half:] - ankle[:-half], axis=2)[held]
    return {
        "frames_above_2cm": int(np.sum(height > 0.02)),
        "max_floor_gap_mm": round(1000 * height.max(), 2),
        "half_second_ankle_drift_p95_mm": round(1000 * np.percentile(drift, 95), 2)
        if drift.size
        else None,
    }


def dense_contacts(model, q):
    """Check self-contact at four times the source frame rate."""
    data = mujoco.MjData(model)
    hits = 0
    for pose in samples(q):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        hits += any(0 not in c.geom for c in data.contact)
    return hits


def joint_only(model, q, fps):
    """Negative control: no root force or balance controller. Stop at 30 deg pelvis tilt."""
    data = mujoco.MjData(model)
    data.qpos[:] = q[0]
    at = CubicSpline(np.arange(len(q)) / fps, q, bc_type="clamped")
    dt = model.opt.timestep
    for i in range(int((len(q) - 1) / fps / dt)):
        data.ctrl[:] = at(i * dt)[7:]
        mujoco.mj_step(model, data)
        if data.xmat[1, 8] < np.cos(np.deg2rad(30)) or data.qpos[2] < 0.5:
            return round(data.time, 3)
    return None


def playback_report(model, raw, edited, fps):
    hold = np.tile(model.key("stand").qpos, (60 * fps + 1, 1))
    return {
        "self_contact_samples_4x": dense_contacts(model, edited),
        "joint_only_stop_seconds": {
            "standing_60s": joint_only(model, hold, fps),
            "original": joint_only(model, raw, fps),
            "edited": joint_only(model, edited, fps),
        },
    }
