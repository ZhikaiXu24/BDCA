"""Continuous local exposure proxies for upright 50 Hz G1 trajectories.

These engineering scales are screening bands, not hardware limits. No file
statistics or sample identifiers are used for thresholds. Radians, meters, seconds.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .model import FPS, HOME, diff, fk, fkmodel, rot, soles, window, yaw

GROUPS = {
    "left_leg": slice(0, 6),
    "right_leg": slice(6, 12),
    "waist": slice(12, 15),
    "left_arm": slice(15, 22),
    "right_arm": slice(22, 29),
}
SIDES = ["left", "right"]
# Soft speed budgets for motion curation. These are NOT motor rated speeds.
SPEED = np.array(
    [5.0, 4.0, 5.0, 8.0, 6.0, 3.0] * 2 + [4.0, 3.0, 3.0] + [9.0, 7.0, 9.0, 8.0, 9.0, 6.0, 6.0] * 2
)


def smooth(x, width):
    return gaussian_filter1d(np.asarray(x, dtype=float), width * FPS, axis=0, mode="nearest")


def envelope(x, span=0.16, sigma=0.075):
    return smooth(
        maximum_filter1d(x, max(1, int(round(span * FPS))), axis=0, mode="nearest"), sigma
    )


def runs(flag):
    edges = np.diff(np.r_[0, np.asarray(flag, dtype=np.int8), 0])
    return zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0))


def turns(heading):
    """Detect sustained rotations by signed heading excursion, not wrapped endpoints."""
    h = smooth(heading, 0.115)
    speed = diff(h)
    events = []
    for direction in [1, -1]:
        active = direction * speed > 0.52
        for a, b in runs(active):
            if b - a < 6:
                continue
            # Include the low-speed approach and recovery through the next stop.
            while a > 0 and direction * speed[a - 1] > 0.07:
                a -= 1
            while b < len(h) and direction * speed[b] > 0.07:
                b += 1
            if events and events[-1][:2] == (a, b):
                continue
            excursion = h[b - 1] - h[a]
            if abs(excursion) < np.deg2rad(110):
                continue
            events.append((int(a), int(b), float(excursion)))
    return sorted(set(events))


def analyze(q):
    m = fkmodel()
    p, _ = fk(q)
    bottom = soles(q)
    ankle = p[:, [6, 12]]
    y = yaw(q)
    tilt = np.rad2deg(np.arccos(np.clip(rot(q).as_matrix()[:, 2, 2], -1.0, 1.0)))
    j = q[:, 7:]
    # Range-of-motion use and dynamic load are separate signals.
    low, hi = m.jnt_range[1:].T
    rom = np.maximum((j - HOME) / (hi - HOME), (HOME - j) / (HOME - low))
    speed = np.abs(diff(j)) / SPEED
    accel = np.abs(diff(diff(j))) / (SPEED * 19)
    dynamic = np.maximum(window(speed, 0.82, 1.8), window(accel, 0.75, 2.25))
    signals = {}
    for group, idx in GROUPS.items():
        signals[group + "_fast"] = envelope(dynamic[:, idx].max(1))
        signals[group + "_rom"] = envelope(window(rom[:, idx].max(1), 0.84, 0.99))
    signals["lean"] = envelope(window(tilt, 16, 35))
    signals["deep"] = envelope(window(0.76 - q[:, 2], 0.075, 0.20))
    signals["base_fast"] = envelope(window(np.linalg.norm(diff(q[:, :3]), axis=1), 0.55, 1.25))
    signals["spin"] = envelope(window(abs(diff(y)), 1.8, 5.5))
    signals["base_jerk"] = envelope(
        window(np.linalg.norm(diff(diff(q[:, :3])), axis=1), 10.0, 31.0)
    )
    signals["wide"] = envelope(
        window(np.linalg.norm(ankle[:, 0, :2] - ankle[:, 1, :2], axis=1), 0.44, 0.78)
    )
    # An elevated foot alone is not a jump. Require both soles to lift,
    # plus upward/downward base motion to distinguish a constant floor bias.
    contact_gap = bottom.min(1)
    vertical_speed = np.abs(diff(smooth(q[:, 2], 0.035)))
    flight = window(contact_gap, 0.013, 0.047) * maximum_filter1d(
        window(vertical_speed, 0.24, 0.56), 11
    )
    signals["jump"] = envelope(flight, 0.23, 0.08)
    for i, s in enumerate(SIDES):
        gap = np.maximum(ankle[:, i, 2] - ankle[:, 1 - i, 2], bottom[:, i] - bottom[:, 1 - i])
        signals[s + "_lift"] = envelope(window(gap, 0.18, 0.46), 0.22, 0.085)
    rotation_events = turns(y)
    turn_event = np.zeros(len(q))
    for a, b, _ in rotation_events:
        turn_event[a:b] = 1.0
    signals["turn"] = envelope(turn_event, 0.18, 0.08)
    return dict(
        signals=signals,
        turns=rotation_events,
        foot=bottom,
        tilt=tilt,
        rom=rom,
        speed=speed,
        accel=accel,
    )


def describe(q, r):
    from .model import NAMES

    signals = r["signals"]
    events = []
    for k, v in signals.items():
        for a, b in runs(v >= 0.35):
            a = int(a)
            b = int(b)
            i = a + int(np.argmax(v[a:b]))
            name = None
            if k.endswith(("_fast", "_rom")) and k.rsplit("_", 1)[0] in GROUPS:
                idx = GROUPS[k.rsplit("_", 1)[0]]
                raw = r["rom"] if k.endswith("_rom") else np.maximum(r["speed"], r["accel"])
                name = NAMES[idx.start + int(np.argmax(raw[a:b, idx].max(0)))]
            events.append(
                dict(
                    feature=k,
                    start=a / FPS,
                    end=b / FPS,
                    peak_s=i / FPS,
                    exposure=round(float(v[i]), 4),
                    joint=name,
                )
            )
    return dict(
        duration_s=len(q) / FPS,
        peak_tilt_deg=float(r["tilt"].max()),
        max_foot_m=float(r["foot"].max()),
        turns=[
            dict(start=a / FPS, end=b / FPS, degrees=float(np.rad2deg(d))) for a, b, d in r["turns"]
        ],
        events=sorted(events, key=lambda e: e["start"]),
    )
