"""Deterministic CPU evaluator using upstream GRIT GritPolicy and free-base MuJoCo.

One clock replaces UDP scheduling. Observation, alignment, transitions, network,
action scaling, XML and PD settings come from upstream. Delay is in physics ticks.
"""

import argparse
import contextlib
import copy
import hashlib
import io
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from .model import (
    BACK,
    BRIDGE,
    CFG,
    CTRL,
    FPS,
    GRIT,
    HOME,
    ORDER,
    TRACK,
    model,
    read_motion,
    report,
)

sys.path.insert(0, str(GRIT / "src"))
from common.utils import DictToClass
from runtime.grit_policy import GritONNXModel, GritPolicy


class State:
    config = DictToClass(CTRL)
    default_qpos = np.asarray(CTRL["default_qpos"], np.float32)
    dof_size = 29

    def update(self, d):
        self.qj = d.qpos[7:][BACK].astype(np.float32)
        self.dqj = d.qvel[6:][BACK].astype(np.float32)
        self.quat = d.qpos[3:7].astype(np.float32)
        self.gyro = d.sensor("imu_ang_vel").data.astype(np.float32)


class StrictGrit(GritPolicy):
    # Fail closed instead of silently falling back to default control on ONNX errors.
    def compute_action(self):
        self.last_action.fill(np.nan)
        a = super().compute_action()
        if not np.isfinite(self.last_action).all() or not np.isfinite(a).all():
            raise RuntimeError("GRIT ONNX forward failed")
        return a


def make_policy(path, c):
    conf = copy.deepcopy(TRACK)
    conf["_config_dir"] = str(CFG)
    conf["motion_source"]["npz"].update(primary="clip", loop=False)
    conf["motions"] = [dict(name="clip", path=str(path.resolve()), start=0, end=-1)]
    # Avoid pinning concurrent evaluations to the same four cores.
    GritONNXModel.CPU_AFFINITY = ()
    GritONNXModel.CPU_THREADS = 1
    p = StrictGrit("tracking", DictToClass(conf), c)
    p.fade_in()
    p.source.play_from_start()
    return p


def tilt(q):
    return np.rad2deg(np.arccos(np.clip(1 - 2 * np.sum(q[:, 4:6] ** 2, axis=1), -1.0, 1.0)))


def first_fall(q):
    # Three consecutive samples, backdate to first. Intended for standing dance only.
    flag = (q[:, 2] < 0.42) | (tilt(q) > 65)
    k = np.flatnonzero(flag[:-2] & flag[1:-1] & flag[2:])
    return int(k[0]) if len(k) else len(q)


def summary(q, ref, prefix, n):
    fall = first_fall(q)
    valid = np.clip(fall - prefix, 0, n)
    err = q[prefix : prefix + valid, 7:] - ref[prefix : prefix + valid, 7:]
    return dict(
        duration=n / FPS,
        complete=bool(fall == len(q)),
        motion_complete=bool(valid == n),
        first_fall_s=None if fall == len(q) else (fall - prefix) / FPS,
        completion=round(float(valid / n), 5),
        root_z_min=float(q[:, 2].min()),
        tilt_max_deg=float(tilt(q).max()),
        valid_rmse_rad=float(np.mean(err**2) ** 0.5) if valid else None,
    )


def run(path, out=None, delay=1, friction=1.0, payload=0.0, tail=120, quiet=False):
    """Use same headless runner on controls and edits. No post-fall resets."""
    start = time.monotonic()
    path = Path(path)
    ref_in = read_motion(path)
    m = model()
    d = mj.MjData(m)
    if friction != 1.0:
        ids = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        m.geom_friction[ids, 0] *= friction
    if payload:
        m.body_mass[m.body("torso_link").id] += payload
        mj.mj_setConst(m, d)
    ticks = BRIDGE["freq"]["state_decimation"]
    if not (0 <= delay < ticks and ticks * FPS == BRIDGE["freq"]["physical_hz"]):
        raise ValueError("Unsupported timing")
    d.qpos[:7] = BRIDGE["root_qpos_control"]
    d.qpos[7:] = HOME
    mj.mj_forward(m, d)
    c = State()
    c.update(d)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        p = make_policy(path, c)
    prefix = int(p.transition_steps)
    n = len(ref_in)
    if p.ref_len != prefix + n + 1:
        raise RuntimeError("Reference length mismatch")
    total = prefix + n + tail
    qs = np.empty((total, 36))
    vs = np.empty((total, 35))
    refs = np.empty_like(qs)
    targets = np.empty((total, 29), np.float32)
    controls = np.empty((total, ticks, 29), np.float32)
    contacts = np.zeros((total, ticks, 4), np.int16)  # left/right sole, other-floor, self
    floor = m.geom("floor").id
    parts = np.full(m.ngeom, 2)
    for side, s in enumerate(("left", "right")):
        parts[m.geom_bodyid == m.body(s + "_ankle_roll_link").id] = side
    kp = np.asarray(CTRL["kps"], np.float32)[ORDER].astype(float)
    kd = np.asarray(CTRL["kds"], np.float32)[ORDER].astype(float)
    lo, hi = m.actuator_ctrlrange.T
    last = HOME.copy()
    with contextlib.redirect_stdout(log):
        for i in range(total):
            c.update(d)
            p.update_obs()
            target = (c.default_qpos + p.compute_action())[ORDER].astype(float)
            targets[i] = target
            j = p.ref_idx
            refs[i, :3] = p.ref_root_pos[j]
            refs[i, 3:7] = p.ref_root_quat[j]
            refs[i, 7:] = p.ref_joint_pos[j, ORDER]
            for t in range(ticks):
                use = last if t < delay else target
                torque = kp * (use - d.qpos[7:]) - kd * d.qvel[6:]
                d.ctrl[:] = np.clip(torque, lo, hi)
                controls[i, t] = d.ctrl
                mj.mj_step(m, d)
                for a, b in d.contact.geom:
                    k = parts[b] if a == floor else (parts[a] if b == floor else 3)
                    contacts[i, t, k] += 1
            qs[i] = d.qpos
            vs[i] = d.qvel
            last = target
            p.post_step()
    if (
        abs(d.time - total / FPS) > 1e-6
        or not np.isfinite(qs).all()
        or any(w.number for w in d.warning)
    ):
        raise RuntimeError(f"Physics integration issue {d.time=} {d.warning}")
    if not np.allclose(refs[prefix : prefix + n, 7:], ref_in[:, 7:], atol=2.0e-6):
        raise RuntimeError("GRIT joint order/time alignment failed")
    stats = summary(qs, refs, prefix, n)
    stats.update(
        delay_ticks=delay,
        friction_scale=friction,
        payload_kg=payload,
        input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        onnx_sha256=hashlib.sha256(Path(p.policy_path).read_bytes()).hexdigest(),
        physics_steps=total * ticks,
        elapsed_s=round(time.monotonic() - start, 3),
        mujoco=mj.mj_versionString(),
        onnx_provider=p.module.ort_session.get_providers(),
    )
    trace = dict(
        q=qs,
        v=vs,
        ref=refs,
        target=targets,
        ctrl=controls,
        contacts=contacts,
        prefix=prefix,
        n=n,
        tail=tail,
        fps=FPS,
    )
    if out is not None:
        out = Path(out)
        out.mkdir(exist_ok=False, parents=True)
        np.savez_compressed(out / "rollout.npz", **trace)
        (out / "policy.log").write_text(log.getvalue())
        report(out / "summary.json", stats)
    if not quiet:
        print(str(path), stats, flush=True)
    return stats, trace


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("path", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--delay", type=int, default=1)
    a.add_argument("--friction", type=float, default=1.0)
    a.add_argument("--payload", type=float, default=0.0)
    run(**vars(a.parse_args()))
