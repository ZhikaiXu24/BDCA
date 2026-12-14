"""Local motion repair on the original, yaw-only G1 retargeting timeline."""

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d, minimum_filter1d

from g1_motion.clearance import separate
from g1_motion.robot import ease, local_ankles, smooth, soften


def window(mask, fps, hold, fade):
    """One at an event, exactly zero away from its shoulders."""
    if not mask.any():
        return np.zeros(len(mask))
    distance = distance_transform_edt(~mask) / fps
    return 1 - ease((distance - hold) / fade)


def fast_frames(x, fps, threshold):
    fast = abs(np.diff(x, axis=0)) * fps > threshold
    if fast.ndim == 2:
        fast = fast.any(axis=1)
    return np.r_[fast, False] | np.r_[False, fast]


def heading(q, fps):
    """Repair spins across the angle seam and short reversals with waist counter-twist."""
    a = 2 * np.arctan2(q[:, 6], q[:, 3])
    angle = np.arctan2(np.sin(a), np.cos(a))
    snap = fast_frames(np.unwrap(a), fps, np.deg2rad(460))
    turn = window((abs(angle) > np.deg2rad(95)) | snap, fps, 0.24, 0.39)
    bridge = np.deg2rad(14) * smooth(np.sin(angle), 0.17 * fps)
    yaw = angle + turn * (bridge - angle)
    # Use the same window for the opposing waist impulse, not for lean or side bend.
    waist = q[:, 19]
    waist += turn * (0.65 * smooth(waist, 0.12 * fps) - waist)

    # Ordinary hip accents survive. Only round off excessive excursions and fast sweeps.
    span = round(fps)
    sweep = maximum_filter1d(yaw, span) - minimum_filter1d(yaw, span)
    excess = np.clip(1 - np.deg2rad(65) / np.maximum(sweep, 0.01), 0, 0.42)
    reduction = smooth(maximum_filter1d(excess, span), 0.075 * fps)
    yaw *= 1 - reduction
    limit = np.deg2rad(37)
    extra = np.maximum(abs(yaw) - limit, 0.0)
    width = np.deg2rad(8)
    yaw -= np.sign(yaw) * (extra - width * np.tanh(extra / width))
    w = window(fast_frames(yaw, fps, np.deg2rad(156)), fps, 0.10, 0.22)
    # Blend through momentum on a sweep, but fade earlier when the dancer stops.
    moving = window(fast_frames(angle, fps, np.deg2rad(3)), fps, 0.05, 0.145)
    w = np.minimum(w, moving)
    if w.any():
        fit = soften(yaw[:, None], fps, np.deg2rad(113)).ravel()
        yaw += w * (fit - yaw)
    changed = (turn > 0) | (reduction > 0) | (extra > 0) | (w > 0)
    q[changed, 3] = np.cos(yaw[changed] / 2)
    q[changed, 6] = np.sin(yaw[changed] / 2)
    return window(snap, fps, 0.04, 0.14)


def repair(model, source, fps):
    """Modify brief events in the source poses without changing the music timeline."""
    q = source.copy()
    flip = heading(q, fps)
    # A one-frame reversal can also corrupt the IK solution at that frame.
    for part in (q[:, :3], q[:, 7:19], q[:, 20:]):
        part += flip[:, None] * (smooth(part, 0.047 * fps) - part)
    running = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) * fps > 0.84
    w = window(np.r_[running, False] | np.r_[False, running], fps, 0.05, 0.14)
    q[:, :3] += w[:, None] * (smooth(q[:, :3], 0.065 * fps) - q[:, :3])

    # Treat high kicks and fast strokes separately. Keep the opposite leg untouched.
    z = local_ankles(model, q)[:, :, 2]
    for side in (0, 1):
        start = 7 + side * 6
        leg = q[:, start : start + 6]
        high = np.clip((z[:, side] - z[:, 1 - side] - 0.245) / 0.145, 0, 1)
        height = smooth(maximum_filter1d(high, 2 * round(fps * 0.105) + 1), fps * 0.043)
        fast = window(fast_frames(leg, fps, 8.0), fps, 0.055, 0.132)
        leg += (0.72 * height[:, None]) * (smooth(leg, fps * 0.115) - leg)
        if fast.any():
            leg += fast[:, None] * (soften(leg, fps, 7.05) - leg)
    for arm in (q[:, 22:29], q[:, 29:]):
        fast = window(fast_frames(arm, fps, 8.0), fps, 0.05, 0.13)
        arm += fast[:, None] * (smooth(arm, fps * 0.047) - arm)
    separate(model, q, fps)
    return q
