"""Separate target fidelity, closed-loop tracking and physical exposure.

Positions are relative to the pelvis translation only. No per-frame heading
alignment, no dynamic time warping and no comparison beyond the first fall.
"""

import numpy as np

from .model import FPS, diff, fk, fkmodel, soles, yaw
from .sim import first_fall, tilt

# L/R knee, ankle, torso, L/R shoulder, elbow, wrist. Add a virtual crown point.
JOINTS = [4, 6, 10, 12, 15, 17, 19, 22, 24, 26, 29]


def keys(q):
    p, r = fk(q)
    from scipy.spatial.transform import Rotation

    crown = p[:, 15] + Rotation.from_quat(r[:, 15], scalar_first=True).apply([0.0, 0.0, 0.41])
    return np.concatenate([p[:, JOINTS], crown[:, None]], axis=1) - q[:, None, :3]


def rms(v):
    return float(np.mean(v * v) ** 0.5)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def p95(v):
    return float(np.percentile(v, 95))


def corr(a, b):
    x = a - a.mean(axis=0)
    y = b - b.mean(axis=0)
    if rms(x) < 1.0e-7:
        return float(rms(x - y) < 1.0e-6)
    return float(np.mean(x * y) / max(1.0e-12, rms(x) * rms(y)))


def flight_stats(contacts):
    from .risk import runs

    # Longest uninterrupted airborne run at the original physics rate.
    fps = contacts.shape[1] * FPS
    spans = [int(b - a) / fps for a, b in runs((contacts[:, :, :2].sum(2) == 0).ravel())]
    return dict(
        longest_flight_s=max(spans, default=0.0), flight_ge80_ms=sum(x >= 0.080 for x in spans)
    )


def edit_metrics(a, b):
    x = keys(a)
    y = keys(b)
    if len(x) != len(y):
        raise ValueError("Frame count mismatch")
    h = soles(b)
    ref = soles(a)
    m = fkmodel()
    high = b[:, 7:] - m.jnt_range[1:, 1]
    low = m.jnt_range[1:, 0] - b[:, 7:]
    return dict(
        ref_step_p99_deg=np.rad2deg(np.percentile(abs(np.diff(b[:, 7:], axis=0)).max(1), 99)),
        ref_xy_change_peak_m=norm(a[:, :2] - b[:, :2]).max(),
        ref_peak_flight_m=h.min(1).max(),
        ref_min_height_m=b[:, 2].min(),
        edit_cm=100 * norm(x - y).mean(),
        pose_corr=corr(x, y),
        spread_ratio=rms(y - y.mean(0)) / max(1.0e-9, rms(x - x.mean(0)))
        if rms(x - x.mean(0)) > 1e-7
        else None,
        speed_corr=corr(norm(diff(x)), norm(diff(y))),
        edit_mae_deg=np.rad2deg(abs(a[:, 7:] - b[:, 7:]).mean()),
        q_step_max_deg=np.rad2deg(abs(np.diff(b[:, 7:], axis=0)).max()),
        q_speed_max=abs(diff(b[:, 7:])).max(),
        ref_tilt_peak_deg=tilt(b).max(),
        limit_excess_deg=np.rad2deg(max(0.0, float(high.max()), float(low.max()))),
        foot_clear_peak_m=h.max(),
        ref_ankle_gap_peak_m=np.ptp(y[:, [1, 3], 2], axis=1).max(),
        ref_min_sole_cm=h.min() * 100,
        ref_ground_depth_mm=(-h).clip(min=0).mean() * 1000,
        ref_double_flight_s=np.count_nonzero(h.min(1) > 0.025) / FPS,
        contact_agreement=np.mean((ref < 0.028) == (h < 0.028)),
        yaw_path_deg=np.rad2deg(abs(np.diff(yaw(b))).sum()),
    )


def motion(trace):
    start = int(trace["prefix"])
    return slice(start, start + int(trace["n"]))


def valid_len(trace):
    return int(np.clip(first_fall(trace["q"]) - int(trace["prefix"]), 0, int(trace["n"])))


def measure(trace, original, common=None):
    """original is the unedited, initially aligned reference, without transitions."""
    s = motion(trace)
    num = valid_len(trace)
    if common is not None:
        num = min(num, common)
    if num < 4:
        return dict(evaluated_s=num / FPS)
    q = trace["q"][s][:num]
    ref = trace["ref"][s][:num]
    raw = original[:num]
    contacts = trace["contacts"][s][:num]
    ctrl = trace["ctrl"][s][:num]
    m = fkmodel()
    lim = m.actuator_ctrlrange[:, 1]
    x = keys(q)
    y = keys(ref)
    z = keys(raw)
    t = tilt(q)
    c = (contacts[:, :, :2] > 0).mean(1) > 0.5
    feet = soles(q, points=True)
    # Approximate slip: speed of the material point at the lowest capsule end,
    # restricted to consecutive contacts. Do not differentiate a switching index.
    idx = np.argmin(feet[:-1, :, :, 2], axis=2)
    delta = np.take_along_axis(np.diff(feet[:, :, :, :2], axis=0), idx[:, :, None, None], axis=2)[
        :, :, 0
    ]
    slip = norm(delta)[c[:-1] & c[1:]] * FPS
    delta_yaw = np.abs(np.angle(np.exp(1j * (yaw(q) - yaw(ref)))))
    joint_err = q[:, 7:] - ref[:, 7:]
    return dict(
        **flight_stats(contacts),
        evaluated_s=num / FPS,
        rmse_rad=rms(joint_err),
        orig_rmse_rad=rms(q[:, 7:] - raw[:, 7:]),
        own_kp_cm=100 * norm(x - y).mean(),
        orig_kp_cm=100 * norm(x - z).mean(),
        orig_corr=corr(z, x),
        own_yaw_p95_deg=np.rad2deg(p95(delta_yaw)),
        orig_xy_peak_m=norm(q[:, :2] - raw[:, :2]).max(),
        drift_mean_m=norm(q[:, :2] - ref[:, :2]).mean(),
        drift_peak_m=norm(q[:, :2] - ref[:, :2]).max(),
        drift_end_m=norm(q[-1, :2] - ref[-1, :2]),
        tilt_peak_deg=t.max(),
        tilt_p95_deg=p95(t),
        tilt_gt25_s=np.sum(t > 25) / FPS,
        speed_corr_actual=corr(norm(diff(z)), norm(diff(x))),
        active_ratio=rms(x - x.mean(0)) / max(1.0e-9, rms(z - z.mean(0)))
        if rms(z - z.mean(0)) > 1e-7
        else None,
        zmin_m=q[:, 2].min(),
        jerk_mean=np.abs(np.diff(q[:, 7:], n=3, axis=0)).mean() * FPS**3,
        saturation_pct=100 * (np.abs(ctrl) >= lim - 1e-4).mean(),
        peak_ratio_p95=p95((np.abs(ctrl) / lim).max((1, 2))),
        energy_proxy=np.mean(np.sum((ctrl / lim) ** 2, axis=2)),
        foot_slip_mps=float(np.mean(slip)) if len(slip) else None,
        flight_s=(contacts[:, :, :2].sum(2) == 0).mean() * num / FPS,
        floor_other_s=(contacts[:, :, 2] > 0).mean() * num / FPS,
        self_contact_s=(contacts[:, :, 3] > 0).mean() * num / FPS,
        ankle_gap_peak_m=np.ptp(x[:, [1, 3], 2], axis=1).max(),
    )
