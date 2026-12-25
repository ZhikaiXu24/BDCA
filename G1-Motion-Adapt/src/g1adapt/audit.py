"""Separate 50 Hz feedback, requested setpoints and the 200 Hz actuator command."""

import numpy as np

from .metrics import motion
from .model import FPS, NAMES, fk, fkmodel


def exposure(trace):
    s = motion(trace)
    m = fkmodel()
    lo, hi = m.jnt_range[1:].T
    actual = trace["q"][s, 7:]
    goals = trace["target"][s]
    ctrl = trace["ctrl"][s]
    limit = m.actuator_ctrlrange[:, 1]
    assert np.allclose(-limit, m.actuator_ctrlrange[:, 0])
    ratio = abs(ctrl) / limit
    return dict(
        clear=np.minimum(actual - lo, hi - actual),
        goal=np.minimum(goals - lo, hi - goals),
        ref=np.minimum(trace["ref"][s, 7:] - lo, hi - trace["ref"][s, 7:]),
        saturation=abs(ctrl) >= limit - 1e-4,
        ratio=ratio,
    )


def joint_audit(trace):
    s = motion(trace)
    z = exposure(trace)
    q = trace["q"][s]
    v = trace["v"][s, 6:]
    joints = []
    for j, k in enumerate(NAMES):
        pos = z["clear"][:, j]
        ratio = z["ratio"][:, :, j]
        item = {
            "joint": k,
            "q_max_excess_deg": np.rad2deg(max(0, -pos.min())),
            "first_min_clearance_s": np.argmin(pos) / FPS,
            "q_limit_samples": int(np.sum(pos < -1.0e-6)),
            "q_peak_speed_rad_s": abs(v[:, j]).max(),
            "peak_control_fraction": ratio.max(),
            "saturated_ticks": int(z["saturation"][:, :, j].sum()),
            "peak_control_s": np.argmax(ratio) / (FPS * ratio.shape[1]),
            "target_outside_samples": int((z["goal"][:, j] < -1.0e-6).sum()),
            "target_max_excess_deg": np.rad2deg(max(0, -z["goal"][:, j].min())),
            "reference_excess_deg": np.rad2deg(max(0, -z["ref"][:, j].min())),
        }
        joints.append(item)
    p, _ = fk(q)
    total = dict(
        q_excess_peak_deg=max(x["q_max_excess_deg"] for x in joints),
        q_peak_speed_rad_s=abs(v).max(),
        q_limit_samples=int((z["clear"] < -1.0e-6).sum()),
        target_outside_samples=int((z["goal"] < -1.0e-6).sum()),
        target_max_excess_deg=max(x["target_max_excess_deg"] for x in joints),
        saturated_ticks=int(z["saturation"].sum()),
        total_ticks=z["saturation"].size,
        pelvis_span_xy_m=np.ptp(q[:, :2], axis=0),
        body_origin_span_xy_m=np.ptp(p[:, :, :2], axis=(0, 1)),
    )
    return {"summary": total, "joints": joints}
