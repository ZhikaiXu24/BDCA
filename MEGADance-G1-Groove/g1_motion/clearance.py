"""Local corrections to contact and joint limits for an upright G1."""

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from g1_motion.robot import ANKLES, smooth


def samples(q):
    frames = np.arange(len(q))
    x = CubicSpline(frames, q, bc_type="clamped")(np.arange(4 * len(q) - 3) / 4)
    x[:, 3:7] /= np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    return x


def spread(error):
    """A small bump covering a violation between frames, without a hard stop."""
    peak = maximum_filter1d(error, 13, axis=0)
    return gaussian_filter1d(peak, 3, axis=0, truncate=2)[::4] * 1.19


def contact_normal(data, c, a, b, crossing):
    # Mesh normals can flip inside a deep overlap. Keep the hands on their
    # own side of the chest during claps, and outside the hips during sweeps.
    lo, hi = sorted((a, b))
    normal = c.frame[:3]
    left = data.xmat[1].reshape(3, 3)[:, 1]
    if crossing:
        return left * np.sign(a - b)
    if 20 <= lo <= 23 and hi >= 27:
        outward = data.xmat[16].reshape(3, 3)[:, 1] * np.sign(a - b)
    elif lo <= 13 and hi >= 20:
        outward = left * (1 if hi <= 23 else -1) * np.sign(b - a)
    else:
        return normal
    return outward if c.dist < -0.005 or normal @ outward < -0.05 else normal


def separate(model, q, fps, *, buffer=False):
    """Move arms off the body or separate crossing legs, never steer the torso."""
    data = mujoco.MjData(model)
    jac = np.empty((3, model.nv))
    lo, hi = model.jnt_range[1:].T
    x = samples(q)
    q[:, 7:] += spread(np.maximum(lo - x[:, 7:], 0)) - spread(np.maximum(x[:, 7:] - hi, 0))
    # Full scan first. Later iterations visit only the neighborhoods just moved.
    active = np.arange(len(x))
    margin = model.geom_margin.copy()
    model.geom_margin[:] = 0.024 if buffer else 0.008
    try:
        for _ in range(24):
            x = samples(q)
            delta = np.zeros_like(x[:, 7:])
            for i in active:
                data.qpos[:] = x[i]
                mujoco.mj_fwdPosition(model, data)
                for c in data.contact:
                    a, b = model.geom_bodyid[c.geom]
                    crossing = 2 <= min(a, b) <= 7 and 8 <= max(a, b) <= 13
                    # Small clearances between a hip and its own pelvis are normal.
                    if crossing:
                        clearance, target = (0.016, 0.027) if buffer else (0.006, 0.015)
                    elif max(a, b) <= 13:
                        clearance, target = 0.0003, 0.0012
                    elif buffer:
                        # A hand brushing the thigh in FK can hit it under controller lag.
                        clearance, target = (
                            (0.032, 0.040)
                            if min(a, b) <= 13 and max(a, b) >= 20
                            else (0.007, 0.014)
                        )
                    else:
                        clearance, target = 0.002, 0.007
                    if min(a, b) == 0 or c.dist > clearance:
                        continue
                    normal = contact_normal(data, c, a, b, crossing)
                    grad = np.zeros(29)
                    for body, sign in ((a, -1.0), (b, 1.0)):
                        mujoco.mj_jac(model, data, jac, None, c.pos, body)
                        grad += sign * (normal @ jac[:, 6:])
                    if crossing:
                        # Only hip roll and yaw should separate the legs.
                        grad[[0, 3, 4, 5, 6, 9, 10, 11]] = 0
                    elif max(a, b) > 13:
                        # When a hand hits a thigh, move the arm, not the stance.
                        grad[:15] = 0
                    need = target - c.dist - grad @ delta[i]
                    delta[i] += max(0, need) * grad / (grad @ grad + 0.0005)
            if not delta.any():
                break
            correction = gaussian_filter1d(delta, 4 * fps * 0.046, axis=0, truncate=2.5)
            q[:, 7:] = np.clip(q[:, 7:] + 1.3 * correction[::4], lo, hi)
            active = np.flatnonzero(maximum_filter1d(correction.any(1), 9))
    finally:
        model.geom_margin[:] = margin
    # Only lift through actual floor penetration. A global ground snap would
    # replace both the original bounce and the height of jumps.
    sole = np.flatnonzero(
        np.isin(model.geom_bodyid, ANKLES) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    floor = []
    for pose in samples(q):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        floor.append((data.geom_xpos[sole, 2] - model.geom_size[sole, 0]).min())
    q[:, 2] += spread(np.maximum(-np.array(floor), 0))


def hand_correction(model, actual, clearance):
    """Compute the arm correction along each approaching palm's separation normal."""
    data = mujoco.MjData(model)
    jac = np.empty((3, model.nv))
    trigger, target = clearance
    hands = [model.body(side + "_wrist_yaw_link").id for side in ("left", "right")]
    margin = model.geom_margin.copy()
    delta = np.zeros((len(actual), 14))
    model.geom_margin[:] = 0
    model.geom_margin[np.isin(model.geom_bodyid, hands)] = 0.070
    try:
        for i, pose in enumerate(actual):
            data.qpos[:] = pose
            mujoco.mj_fwdPosition(model, data)
            for c in data.contact:
                a, b = model.geom_bodyid[c.geom]
                lo, hi = sorted((a, b))
                pair = 20 <= lo <= 23 and hi >= 27
                thigh = 0 < lo <= 13 and hi >= 20
                if not (pair or thigh) or c.dist > trigger:
                    continue
                normal = contact_normal(data, c, a, b, False)
                g = np.zeros(14)
                for body, sign in ((a, -1.0), (b, 1.0)):
                    mujoco.mj_jac(model, data, jac, None, c.pos, body)
                    g += sign * (normal @ jac[:, 21:])
                need = target - c.dist - g @ delta[i]
                delta[i] += max(0, need) * g / (g @ g + 0.001)
    finally:
        model.geom_margin[:] = margin
    return delta


def guide_arms(model, q, fps, actual, hz, clearance):
    """Share a short clearance correction across neighbouring frames and arm joints."""
    change = smooth(hand_correction(model, actual, clearance), 0.058 * hz)
    x = np.arange(len(q)) / fps
    y = np.arange(len(change)) / hz
    add = np.column_stack([np.interp(x, y, g) for g in change.T])
    q[:, 22:] = np.clip(q[:, 22:] + np.clip(1.95 * add, -0.17, 0.17), *model.jnt_range[16:].T)
    separate(model, q, fps)
