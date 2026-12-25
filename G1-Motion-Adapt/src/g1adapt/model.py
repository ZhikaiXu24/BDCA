"""Shared simulation contract, checked policy/actuator order and GRIT motion IO."""

import json
import os
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
GRIT = Path(os.environ.get("GRIT_DIR", ROOT / "third_party/grit")).resolve() / "sim2real"
GMR = Path(os.environ.get("GMR_DIR", ROOT / "third_party/gmr")).resolve()
CFG = GRIT / "config/g1"
FPS = 50


def yaml_config(name):
    return yaml.safe_load((CFG / (name + ".yaml")).read_text())


BRIDGE = yaml_config("bridge")
CTRL = yaml_config("controller")
TRACK = yaml_config("tracking")
NAMES = BRIDGE["mujoco_joint_names"]
ORDER = [CTRL["policy_joint_names"].index(n) for n in NAMES]
BACK = np.argsort(ORDER)
HOME = np.array(CTRL["default_qpos"])[ORDER]
if not (
    NAMES == TRACK["reference_joint_names"] == TRACK["action_joint_names"]
    and BRIDGE["policy_joint_names"] == CTRL["policy_joint_names"]
    and CTRL["control_freq"] == FPS == TRACK["reference_fps"]
):
    raise ValueError("Incorrect G1 configuration or unsupported GRIT release")


def model():
    m = mj.MjModel.from_xml_path(str(CFG / BRIDGE["xml_path"]))
    if not (
        m.nq == 36
        and m.nv == 35
        and m.nu == 29
        and [m.joint(i + 1).name for i in range(m.nu)] == NAMES
        and np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))
    ):
        raise ValueError("Joint order not supported")
    m.opt.timestep = 1 / BRIDGE["freq"]["physical_hz"]
    enums = dict(
        integrator=(mj.mjtIntegrator, "mjINT_"),
        solver=(mj.mjtSolver, "mjSOL_"),
        cone=(mj.mjtCone, "mjCONE_"),
        jacobian=(mj.mjtJacobian, "mjJAC_"),
    )
    for k, v in BRIDGE["mujoco"].items():
        if k in enums:
            enum, prefix = enums[k]
            v = getattr(enum, prefix + v.upper())
        setattr(m.opt, k, v)
    m.dof_armature[6:] = np.array(BRIDGE["joint_armatures"])[ORDER]
    return m


@lru_cache(maxsize=1)
def fkmodel():
    return model()


def check_q(q):
    if q.ndim != 2 or q.shape[1] != 36 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Expected at least two finite 36D frames")
    if np.max(abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)) > 1e-3:
        raise ValueError("Invalid pelvis quaternion")
    return q


def yaw(q):
    w, x, y, z = q[:, 3:7].T
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def rot(q):
    return R.from_quat(q[:, 3:7], scalar_first=True)


def orient(q):
    return R.from_euler("z", yaw(q))


def window(t, lo, hi):
    v = np.clip((t - lo) / (hi - lo), 0, 1)
    return v * v * (3 - 2 * v)


def diff(x):
    return np.gradient(x, axis=0) * FPS


def omega(quat):
    """Centered angular speed in world coordinates, sign-invariant."""
    n, k = quat.shape[:2]
    r = R.from_quat(quat.reshape(-1, 4), scalar_first=True)
    rv = (r[k:] * r[:-k].inv()).as_rotvec().reshape(n - 1, k, 3) * FPS
    return 0.5 * (np.concatenate([rv[:1], rv]) + np.concatenate([rv, rv[-1:]]))


def read_motion(path):
    with np.load(path, allow_pickle=False) as z:
        if not np.isclose(float(z["fps"].item()), FPS):
            raise ValueError("GRIT NPZ must be at 50 Hz")
        return check_q(
            np.column_stack([z["body_pos_w"][:, 0], z["body_quat_w"][:, 0], z["joint_pos"]]).astype(
                float
            )
        )


def fk(q, names=None):
    """Rigid body origins and orientations. No stepping. Default: pelvis + 29 DOF bodies."""
    m = fkmodel()
    ids = m.jnt_bodyid if names is None else [m.body(n).id for n in names]
    p = np.empty((len(q), len(ids), 3))
    r = np.empty((len(q), len(ids), 4))
    d = mj.MjData(m)
    for i, row in enumerate(q):
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        p[i] = d.xpos[ids]
        r[i] = d.xquat[ids]
    return p, r


def export(path, q):
    check_q(q)
    p, r = fk(q)
    # Export continuous hemisphere for downstream linear readers.
    signs = np.where(np.sum(r[1:] * r[:-1], axis=-1) < 0, -1, 1)
    r[1:] *= np.cumprod(signs, axis=0)[..., None]
    z = dict(
        fps=[FPS],
        joint_pos=q[:, 7:],
        joint_vel=diff(q[:, 7:]),
        body_pos_w=p,
        body_quat_w=r,
        body_lin_vel_w=diff(p),
        body_ang_vel_w=omega(r),
    )
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float32) for k, v in z.items()})


def soles(q, points=False):
    """Use all collision capsule end centres and radii in the official bridge."""
    m = fkmodel()
    names = [s + "_ankle_roll_link" for s in ("left", "right")]
    p, r = fk(q, names)
    loc = []
    rad = []
    for name in names:
        ids = np.flatnonzero(
            (m.geom_bodyid == m.body(name).id) & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
        )
        offsets = (
            R.from_quat(m.geom_quat[ids], scalar_first=True).as_matrix()[:, :, 2]
            * m.geom_size[ids, 1, None]
        )
        loc.append(np.concatenate([m.geom_pos[ids] + offsets, m.geom_pos[ids] - offsets]))
        rad.append(np.tile(m.geom_size[ids, 0], 2))
    mat = R.from_quat(r.reshape(-1, 4), scalar_first=True).as_matrix().reshape(-1, 2, 3, 3)
    v = p[:, :, None, :] + np.einsum("tsij,skj->tski", mat, np.array(loc))
    v[..., 2] -= np.array(rad)
    if points:
        return v
    return np.min(v[..., 2], axis=-1)


def report(path, obj):
    def converter(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(repr(x))

    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=converter, allow_nan=False) + "\n"
    )
