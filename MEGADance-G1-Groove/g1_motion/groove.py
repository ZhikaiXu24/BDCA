"""Music-preserving controls for already retargeted, upright G1 motions."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d, minimum_filter1d
from scipy.signal import find_peaks

from g1_motion.robot import ease, smooth


@dataclass(frozen=True)
class Settings:
    """Single correction policy with independent event overrides."""

    turning: str = "preserve"
    jumping: str = "remove"
    high_kick: str = "auto"
    deep_squat: str = "auto"
    expression: str = "natural"

    arm_sigma = 0.028
    leg_speed = 8.1
    turn_rate = 3.75
    pivot_rate = 2.48
    pivot_space = 0.044
    pivot_lift = 0.47
    height_weight = 940
    kick = 0.01
    squat = 0.616
    drift_gain = (2.05, 4.0)
    hip_distance = 0.158
    palm_clearance = (0.052, 0.062)

    @staticmethod
    def clearance(gap):
        # A flat lower bound can turn a small accent into a plateau.
        return 0.046 + 0.019 * ease(gap / 0.080)

    @property
    def kick_blend(self):
        return {"preserve": 0.0, "auto": self.kick, "reduce": 0.72}[self.high_kick]

    @property
    def squat_floor(self):
        return {"preserve": 0.0, "auto": self.squat, "reduce": 0.68}[self.deep_squat]


@dataclass(frozen=True)
class V5(Settings):
    """Fixed v5.0.0 defaults for paired comparisons only."""

    expression: str = "off"
    arm_sigma = 0.036
    leg_speed = 7.6
    turn_rate = 3.35
    pivot_rate = 2.70
    pivot_space = 0.038
    pivot_lift = -0.08
    height_weight = 800
    kick = 0.18
    squat = 0.635
    drift_gain = (2.0, 3.0)
    hip_distance = 0.139
    palm_clearance = (0.038, 0.053)

    @staticmethod
    def clearance(gap):
        return 0.065


DEFAULT = Settings()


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


def limit_slope(y, step):
    """Midpoint of upper and lower bounded-speed envelopes, preserving constant sections."""
    ramp = step * np.arange(len(y))

    def above(z):
        left = np.maximum.accumulate(z + ramp) - ramp
        right = np.maximum.accumulate((z - ramp)[::-1])[::-1] + ramp
        return np.maximum(left, right)

    return 0.5 * (above(y) - above(-y))


def free_heading(q, fps, settings):
    a = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
    snap = fast_frames(a, fps, np.deg2rad(520))
    # An isolated reversal should disappear. A committed turn keeps its final angle.
    w = window(snap, fps, 0.17, 0.24)
    y = a + w * (smooth(a, fps * 0.24) - a)
    cap = settings.turn_rate
    fast = window(fast_frames(y, fps, cap * 0.70), fps, 0.12, 0.2)
    fitted = limit_slope(y, cap / fps)
    y = fitted + fast * (smooth(fitted, 0.073 * fps) - fitted)
    q[:, 3] = np.cos(y / 2)
    q[:, 6] = np.sin(y / 2)
    q[:, 19] += w * (0.72 * smooth(q[:, 19], fps * 0.1) - q[:, 19])
    return window(snap, fps, 0.06, 0.185)


def takeoff(floor, height, fps, policy):
    """Keep short relative peaks only, never a persistent retargeting height offset."""
    allowed = np.zeros(len(height))
    if policy == "remove":
        return allowed
    clearance = smooth(floor, 0.038 * fps)
    moving = smooth(height, 0.044 * fps)
    peaks, meta = find_peaks(clearance, prominence=0.030, distance=0.28 * fps)
    for i, peak in enumerate(peaks):
        a = max(0, peak - round(0.2 * fps), meta["left_bases"][i])
        b = min(len(height) - 1, peak + round(0.2 * fps), meta["right_bases"][i])
        if min(peak - a, b - peak) < 2:
            continue
        rise = moving[peak] - max(moving[a], moving[b])
        h = min(rise, clearance[peak] - max(clearance[a], clearance[b]), 0.072)
        if h < 0.022:
            continue
        radius = np.sqrt(2 * h / 9.81) * fps
        arc = np.maximum(0.0, 1.0 - ((np.arange(len(height)) - peak) / radius) ** 2)
        allowed = np.maximum(allowed, h * arc)
    return smooth(allowed, 0.021 * fps) * (1.0 if policy == "preserve" else 0.45)


def trim_path(q, fps):
    """Keep fast lateral accents, soften only long travel away from the stage center."""
    center = smooth(q[:, :2], 0.78 * fps)
    xy = center - center[0]
    radius = np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1e-6)
    over = np.maximum(0, radius - 0.32)
    q[:, :2] -= xy * ((over - 0.39 * np.tanh(over / 0.39)) / radius)


def prepare_spin(q, fps, settings=DEFAULT):
    """Let a deliberate turn finish, while sharing rotation across both feet."""
    yaw = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
    span = round(fps * 1.75)
    sweep = maximum_filter1d(yaw, span) - minimum_filter1d(yaw, span)
    spin = smooth(ease((sweep - 2.18) / 0.92), 0.15 * fps)
    if spin.any():
        paced = limit_slope(yaw, settings.pivot_rate / fps)
        yaw += spin * (smooth(paced, 0.10 * fps) - yaw)
        q[:, 3] = np.cos(yaw / 2)
        q[:, 6] = np.sin(yaw / 2)
        # Small bias away from crossed knees only during a large turn.
        ready = np.array(
            [-0.34, 0.063, 0.03, 0.71, -0.37, -0.06, -0.34, -0.063, -0.03, 0.71, -0.37, 0.06]
        )
        q[:, 7:19] += (spin * 0.07)[:, None] * (ready - q[:, 7:19])
    return spin
