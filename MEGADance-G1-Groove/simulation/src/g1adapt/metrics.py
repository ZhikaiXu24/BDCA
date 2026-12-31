"""Separate target fidelity, closed-loop tracking and physical exposure.

Positions are relative to the pelvis translation only. No per-frame heading
alignment, no dynamic time warping and no comparison beyond the first fall.
"""

import numpy as np

from .model import FPS, soles, yaw
from .sim import first_fall


def runs(flag):
    edges = np.diff(np.r_[0, np.asarray(flag, dtype=np.int8), 0])
    return zip(np.flatnonzero(edges > 0), np.flatnonzero(edges < 0))


def motion(trace):
    start = int(trace["prefix"])
    return slice(start, start + int(trace["n"]))


def valid_len(trace):
    return int(np.clip(first_fall(trace["q"]) - int(trace["prefix"]), 0, int(trace["n"])))


def measure(trace):
    s = motion(trace)
    num = valid_len(trace)
    if num < 4:
        return {}
    q = trace["q"][s][:num]
    ref = trace["ref"][s][:num]
    contacts = trace["contacts"][s][:num]
    c = (contacts[:, :, :2] > 0).mean(1) > 0.5
    feet = soles(q, points=True)
    # Approximate slip: speed of the material point at the lowest capsule end,
    # restricted to consecutive contacts. Do not differentiate a switching index.
    idx = np.argmin(feet[:-1, :, :, 2], axis=2)
    delta = np.take_along_axis(np.diff(feet[:, :, :, :2], axis=0), idx[:, :, None, None], axis=2)[
        :, :, 0
    ]
    slip = np.linalg.norm(delta, axis=-1)[c[:-1] & c[1:]] * FPS
    yaw_error = np.abs(np.angle(np.exp(1j * (yaw(q) - yaw(ref)))))
    airborne = (contacts[:, :, :2].sum(2) == 0).ravel()
    longest = max((b - a for a, b in runs(airborne)), default=0)
    return dict(
        rmse_rad=float(np.mean((q[:, 7:] - ref[:, 7:]) ** 2) ** 0.5),
        own_yaw_p95_deg=np.rad2deg(np.percentile(yaw_error, 95)),
        foot_slip_mps=float(np.mean(slip)) if len(slip) else None,
        longest_flight_s=float(longest) / (contacts.shape[1] * FPS),
    )
