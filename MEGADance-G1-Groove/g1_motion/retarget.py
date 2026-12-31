"""SMPL-22 to G1. Adapted from our InfiniteDance project extension."""

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

HIPS = (1, 2)
KNEES = (4, 5)
ANKLES = (7, 8)
TOES = (10, 11)


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


SIDES = ("left", "right")
SHOULDERS = (16, 17)
ELBOWS = (18, 19)
WRISTS = (20, 21)


def body_ids(model, link):
    return [model.body(f"{side}_{link}_link").id for side in SIDES]


def motion_targets(model, data, joints, ankles, foot_geoms):
    """Convert Y-up source joints to +X-forward targets at G1 limb proportions."""
    source = joints[..., [2, 0, 1]].astype(np.float64)
    source[..., :2] -= source[0, 0, :2].copy()
    lateral = source[:, 1] - source[:, 2]
    yaw = np.unwrap(np.arctan2(-lateral[:, 0], lateral[:, 1]))
    root_rotation = Rotation.from_euler("z", yaw).as_matrix()
    rest = data.xpos.copy()
    pelvis = model.body("pelvis").id
    torso = model.body("torso_link").id
    hips = body_ids(model, "hip_pitch")
    knees = body_ids(model, "knee")
    shoulders = body_ids(model, "shoulder_pitch")
    elbows = body_ids(model, "elbow")
    wrists = body_ids(model, "wrist_yaw")

    leg = np.linalg.norm(rest[knees] - rest[hips], axis=-1) + np.linalg.norm(
        rest[ankles] - rest[knees], axis=-1
    )
    source_leg = np.linalg.norm(source[:, KNEES] - source[:, HIPS], axis=-1) + np.linalg.norm(
        source[:, ANKLES] - source[:, KNEES], axis=-1
    )
    scale = leg.mean() / np.median(source_leg)

    root_goal = source[:, 0] * scale
    root_goal[:, 2] += data.qpos[2] - np.median(root_goal[:, 2])
    root_goal = gaussian_filter1d(root_goal, 0.7, axis=0)
    knee_goal = root_goal[:, None] + np.einsum(
        "tij,kj->tki", root_rotation, rest[hips] - rest[pelvis]
    )
    knee_goal += (
        unit(source[:, KNEES] - source[:, HIPS])
        * np.linalg.norm(rest[knees] - rest[hips], axis=-1)[None, :, None]
    )

    ankle_goal = source[:, ANKLES] * scale
    for side, geoms in enumerate(foot_geoms):
        bottom = data.geom_xpos[geoms, 2] - model.geom_size[geoms, 0]
        neutral_height = rest[ankles[side], 2] - bottom.min()
        ankle_goal[:, side, 2] = neutral_height + source[:, TOES[side], 2] * scale

    torso_source = gaussian_filter1d(source[:, SHOULDERS], 0.8, axis=0)
    up = unit(torso_source.mean(axis=1) - source[:, 0])
    left = unit(torso_source[:, 0] - torso_source[:, 1])
    forward = unit(np.cross(left, up))
    up = np.cross(forward, left)
    torso_rotation = np.stack((forward, left, up), axis=-1)
    shoulder_offset = rest[shoulders] - rest[torso]
    shoulder_goal = (root_goal + (rest[torso] - rest[pelvis]))[:, None] + np.einsum(
        "tij,kj->tki", torso_rotation, shoulder_offset
    )
    upper = np.linalg.norm(rest[elbows] - rest[shoulders], axis=-1)
    lower = np.linalg.norm(rest[wrists] - rest[elbows], axis=-1)
    elbow_goal = shoulder_goal + upper[None, :, None] * unit(
        source[:, ELBOWS] - source[:, SHOULDERS]
    )
    wrist_goal = elbow_goal + lower[None, :, None] * unit(source[:, WRISTS] - source[:, ELBOWS])

    arms = gaussian_filter1d(np.concatenate((elbow_goal, wrist_goal), axis=1), 0.7, axis=0)
    targets = np.concatenate((root_goal[:, None], knee_goal, ankle_goal, arms), axis=1)
    return [pelvis, *knees, *ankles, *elbows, *wrists], targets, torso_rotation, root_rotation


def retarget(model, joints, fps=30):
    """Map global SMPL-22 joints (Y up, metres) to upright G1 poses."""
    joints = joints.astype(np.float64)
    joints[..., 1] -= np.quantile(joints[:, TOES, 1].min(axis=1), 0.02)
    feet = joints[:, TOES]
    speed = np.linalg.norm(np.gradient(feet, axis=0), axis=2) * fps
    contacts = (feet[:, :, 1] < 0.08) & (speed < 0.35)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if model.nq != 36 or model.nv != 35 or len(names) != 29:
        raise ValueError("Use the 29-DoF Unitree G1 model with a floating base")

    data = mujoco.MjData(model)
    home = model.key("stand").qpos.copy()
    data.qpos[:] = home
    mujoco.mj_forward(model, data)
    ankles = body_ids(model, "ankle_roll")
    torso = model.body("torso_link").id
    foot_geoms = [
        np.flatnonzero(
            (model.geom_bodyid == ankle) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        )
        for ankle in ankles
    ]
    bodies, targets, torso_rotation, root_rotation = motion_targets(
        model, data, joints, ankles, foot_geoms
    )

    coords = np.r_[0:3, 7 : model.nq]
    dofs = np.r_[0:3, 6 : model.nv]
    limits = model.jnt_range[1:]
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    initial = home[coords]
    regularization = np.r_[np.zeros(3), np.full(29, 0.002)]
    temporal = np.r_[np.full(3, 0.035), np.full(29, 0.015)]
    damping = np.diag(regularization + temporal + 0.002)
    trajectory = np.empty((len(joints), model.nq), dtype=np.float32)

    for frame, target in enumerate(targets):
        quat = Rotation.from_matrix(root_rotation[frame]).as_quat()
        data.qpos[3:7] = quat[[3, 0, 1, 2]]
        foot_rotation = root_rotation[frame]
        previous = data.qpos[coords].copy()
        foot_weight = np.where(contacts[frame], 4.0, 2.2)
        weights = [1.5, 0.58, 0.58, *foot_weight, 0.82, 0.82, 1.0, 1.0]
        orient = [
            (torso, torso_rotation[frame], 0.22),
            *(
                (ankle, foot_rotation, 0.44 if planted else 0.25)
                for ankle, planted in zip(ankles, contacts[frame])
            ),
        ]
        for _ in range(12 if frame == 0 else 5):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            matrix, residual = [], []
            for body, goal, weight in zip(bodies, target, weights):
                mujoco.mj_jacBody(model, data, jacp, None, body)
                matrix.append(weight * jacp[:, dofs])
                residual.append(weight * (goal - data.xpos[body]))
            for body, goal, weight in orient:
                mujoco.mj_jacBody(model, data, None, jacr, body)
                current = data.xmat[body].reshape(3, 3)
                matrix.append(weight * jacr[:, dofs])
                residual.append(weight * Rotation.from_matrix(goal @ current.T).as_rotvec())

            jac = np.concatenate(matrix)
            position = data.qpos[coords]
            rhs = jac.T @ np.concatenate(residual)
            rhs += regularization * (initial - position) + temporal * (previous - position)
            delta = np.linalg.solve(jac.T @ jac + damping, rhs)
            data.qpos[coords] += np.clip(delta, -0.20, 0.20)
            data.qpos[7:] = np.clip(data.qpos[7:], limits[:, 0], limits[:, 1])

        mujoco.mj_kinematics(model, data)
        bottom = min((data.geom_xpos[g, 2] - model.geom_size[g, 0]).min() for g in foot_geoms)
        # Keep contact spheres above the preview floor after the least-squares solve.
        lift = max(0.0, -bottom)
        data.qpos[2] += lift
        trajectory[frame] = data.qpos
    return trajectory.astype(float)
