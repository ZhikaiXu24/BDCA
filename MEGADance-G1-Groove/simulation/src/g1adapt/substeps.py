"""Reintegrate the 50 Hz setpoints via the original bridge PD law for an exact 200 Hz audit.

Does not make a second estimate of tracking success. A log is admissible only
if every q, v and clipped torque matches the existing closed-loop rollout.
A 32-bit saved torque alone is insufficient for exact long-horizon replay.
"""

import numpy as np
import mujoco as mj
from .model import BRIDGE, CTRL, FPS, HOME, ORDER, model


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
