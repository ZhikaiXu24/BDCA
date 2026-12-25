"""Reintegrate the 50 Hz setpoints via the original bridge PD law for an exact 200 Hz audit.

Does not make a second estimate of tracking success. A log is admissible only
if every q, v and clipped torque matches the existing closed-loop rollout.
A 32-bit saved torque alone is insufficient for exact long-horizon replay.
"""

import numpy as np
import mujoco as mj
from .model import BRIDGE, CTRL, FPS, HOME, NAMES, ORDER, model


def reconstruct(z, summary):
    m = model()
    d = mj.MjData(m)
    delay = summary["delay_ticks"]
    if summary["friction_scale"] != 1:
        ids = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        m.geom_friction[ids, 0] *= summary["friction_scale"]
    if summary["payload_kg"]:
        m.body_mass[m.body("torso_link").id] += summary["payload_kg"]
        mj.mj_setConst(m, d)
    d.qpos[:7] = BRIDGE["root_qpos_control"]
    d.qpos[7:] = HOME
    mj.mj_forward(m, d)
    kp = np.asarray(CTRL["kps"], np.float32)[ORDER].astype(float)
    kd = np.asarray(CTRL["kds"], np.float32)[ORDER].astype(float)
    lo, hi = m.actuator_ctrlrange.T
    ticks = BRIDGE["freq"]["state_decimation"]
    n = len(z["q"])
    q = np.empty((n * ticks, m.nq))
    v = np.empty((n * ticks, m.nv))
    torques = np.empty_like(z["ctrl"])
    last = HOME.copy()
    if int(z["fps"]) != FPS or summary["physics_steps"] != n * ticks or not 0 <= delay < ticks:
        raise ValueError("Incompatible clock")
    for i, target in enumerate(z["target"].astype(float)):
        for j in range(ticks):
            use = last if j < delay else target
            d.ctrl[:] = np.clip(kp * (use - d.qpos[7:]) - kd * d.qvel[6:], lo, hi)
            torques[i, j] = d.ctrl
            mj.mj_step(m, d)
            q[i * ticks + j] = d.qpos
            v[i * ticks + j] = d.qvel
        last = target
    for k, a in [("q", q[ticks - 1 :: ticks]), ("v", v[ticks - 1 :: ticks]), ("ctrl", torques)]:
        if not np.array_equal(a, z[k]):
            raise ValueError(f"Invalid audit, {k} differs from original log")
    return m, q, v


def audit(z, summary):
    m, q, v = reconstruct(z, summary)
    hz = int(round(1 / m.opt.timestep))
    step = hz // FPS
    start = int(z["prefix"]) * step
    sl = slice(start, start + int(z["n"]) * step)
    lo, hi = m.jnt_range[1:].T
    clear = np.minimum(q[:, 7:] - lo, hi - q[:, 7:])
    speed = abs(v[:, 6:])
    angles = clear[sl]
    peak_idx = np.unravel_index(angles.argmin(), angles.shape)
    speed_idx = np.unravel_index(speed[sl].argmax(), angles.shape)

    def excess(x):
        return float(np.rad2deg(max(0.0, -x.min())))

    report = dict(
        hz=hz,
        feedback_samples=len(z["q"]),
        physics_steps=len(q),
        exact_match=True,
        exposure_samples=angles.size,
        excess_count=int((angles < -1e-6).sum()),
        excess_time_any_s=(angles < -1e-6).any(1).sum() / hz,
        min_margin_deg=np.rad2deg(angles.min()),
        peak_excess_deg=excess(angles),
        peak_excess_50hz_deg=excess(angles[step - 1 :: step]),
        peak_joint=NAMES[peak_idx[1]],
        closest_after_s=(peak_idx[0] + 1) / hz,
        peak_speed_rad_s=speed[sl].max(),
        speed_joint=NAMES[speed_idx[1]],
        speed_after_s=(speed_idx[0] + 1) / hz,
        incl_transition_peak_excess_deg=excess(clear),
        incl_transition_peak_speed_rad_s=speed.max(),
    )
    return report
