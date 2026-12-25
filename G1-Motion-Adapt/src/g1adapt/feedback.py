"""Offline correction using a seed simulation. Does not change policy or simulation.
Only the exported reference is changed. A second independent rollout is essential.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .geometry import collision_fix
from .metrics import motion, valid_len
from .model import FPS, HOME, diff, fkmodel, orient, rot, soles, window, yaw
from .risk import envelope, runs, smooth


def bounded(v, cap):
    return cap * np.tanh(v / cap)


def grounded_gate(trace):
    """Detect sustained unloaded phases from all four physics substeps."""
    flight = trace["contacts"][motion(trace), :, :2].sum(axis=2).ravel() == 0
    air = np.zeros(len(flight) // 4)
    for a, b in runs(flight):
        if b - a >= 5:
            air[max(0, a // 4 - 2) : min(len(air), (b + 3) // 4 + 2)] = min(1.0, (b - a) / 11)
    return envelope(air, 0.59, 0.13)


def guide(
    base,
    trace,
    *,
    steer=0.24,
    lean=0.70,
    sigma=1.35,
    arm=0.0,
    ground=0.0,
    cap=0.06,
    protect=False,
    lock_heading=False,
):
    """Bounded, low-frequency command bias, gated near uncertain or high-spin intervals."""
    sl = motion(trace)
    q = trace["ref"][sl]
    a = trace["q"][sl]
    if len(q) != len(base) or valid_len(trace) < len(base):
        raise ValueError("Need a matched and completed seed")
    n = len(q)
    res = base.copy()
    phase = np.minimum(np.arange(n), np.arange(n)[::-1]) / FPS
    fade = window(phase, 0.025, 0.35)
    pivot = envelope(window(abs(diff(yaw(q))), 1.5, 4.0), 0.27, 0.1)
    # Heading errors are circular. Never integrate orientation or edit accumulated turns.
    error = np.angle(np.exp(1j * (yaw(q) - yaw(a))))
    spin = bounded(steer * smooth(error, 0.092), 0.135) * (1 - 0.80 * pivot) * fade
    # Slow translation bias in local axes. Do not move the target path to match tracking errors.
    dv = smooth(diff(q[:, :2] - a[:, :2]), sigma)
    body = orient(q).inv().apply(np.c_[dv, np.zeros(n)])
    rv = body[:, [1, 0, 2]] * [-1, 1, 0]
    bias = bounded(rv * lean, cap) * ((1.0 - 0.96 * pivot) * fade)[:, None]
    if protect:
        from .sim import tilt

        busy = np.maximum(window(tilt(q), 11.0, 23.0), window(tilt(a), 13.0, 25.0))
        bias *= 1.0 - 0.9 * envelope(busy)[:, None]
        spin *= 1.0 - 0.55 * envelope(busy)
    res[:, 3:7] = (R.from_euler("z", spin) * rot(base) * R.from_rotvec(bias)).as_quat(
        scalar_first=True
    )
    if lock_heading:
        # Preserve the entire planned yaw curve, including the remaining dance accents.
        delta = yaw(base) - yaw(res)
        res[:, 3:7] = (R.from_euler("z", delta) * rot(res)).as_quat(scalar_first=True)
    if arm:
        bias = smooth(q[:, 22:] - a[:, 22:], 0.053)
        res[:, 22:] += (
            bounded(bias * arm, 0.066)
            * ((1 - pivot) * fade)[:, None]
            * np.array([1.0, 0.72, 0.65, 1.0, 0.22, 0.0, 0.0] * 2)
        )
    if ground:
        w = np.minimum(1.0, grounded_gate(trace) * ground) * (1 - pivot * 0.95)
        # Convert energetic take-offs to a compliant weight shift over the same beat.
        rest = HOME[:12] + np.array([-0.055, 0.0, 0.0, 0.114, -0.059, 0.0] * 2)
        legs = res[:, 7:19]
        relaxed = smooth(legs, 0.115)
        legs += w[:, None] * (0.55 * (relaxed - legs) + 0.45 * (rest - legs))
        res[:, :2] += w[:, None] * (smooth(res[:, :2], 0.14) - res[:, :2]) * 0.6
    limits = fkmodel().jnt_range[1:]
    res[:, 7:] = np.clip(res[:, 7:], limits[:, 0], limits[:, 1])
    if arm or ground:
        collision_fix(res, 0.85, iterations=1)
    old = soles(base).min(1)
    new = soles(res).min(1)
    goal = old if not ground else old * (1 - np.clip(w, 0.0, 1.0))
    res[:, 2] += smooth(goal - new, 0.03)
    return res
