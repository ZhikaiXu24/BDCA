"""Retarget a turn-processed InfiniteDance result to the 29-DoF Unitree G1."""
import argparse
import json
import os
from pathlib import Path

# The server has no windowing session. Callers can select another MuJoCo backend.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from inference.motion_geometry import ANKLES, HIPS, KNEES, TOES, unit

from . import DEFAULT_MODEL
from .render import render_preview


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
        rest[ankles] - rest[knees], axis=-1)
    source_leg = np.linalg.norm(source[:, KNEES] - source[:, HIPS], axis=-1) + np.linalg.norm(
        source[:, ANKLES] - source[:, KNEES], axis=-1)
    scale = leg.mean() / np.median(source_leg)

    root_goal = source[:, 0] * scale
    root_goal[:, 2] += data.qpos[2] - np.median(root_goal[:, 2])
    root_goal = gaussian_filter1d(root_goal, .7, axis=0)
    knee_goal = root_goal[:, None] + np.einsum("tij,kj->tki", root_rotation, rest[hips] - rest[pelvis])
    knee_goal += unit(source[:, KNEES] - source[:, HIPS]) * np.linalg.norm(
        rest[knees] - rest[hips], axis=-1)[None, :, None]

    ankle_goal = source[:, ANKLES] * scale
    for side, geoms in enumerate(foot_geoms):
        bottom = data.geom_xpos[geoms, 2] - model.geom_size[geoms, 0]
        neutral_height = rest[ankles[side], 2] - bottom.min()
        ankle_goal[:, side, 2] = neutral_height + source[:, TOES[side], 2] * scale

    torso_source = gaussian_filter1d(source[:, SHOULDERS], .8, axis=0)
    up = unit(torso_source.mean(axis=1) - source[:, 0])
    left = unit(torso_source[:, 0] - torso_source[:, 1])
    forward = unit(np.cross(left, up))
    up = np.cross(forward, left)
    torso_rotation = np.stack((forward, left, up), axis=-1)
    shoulder_offset = rest[shoulders] - rest[torso]
    shoulder_goal = (root_goal + (rest[torso] - rest[pelvis]))[:, None] + np.einsum(
        "tij,kj->tki", torso_rotation, shoulder_offset)
    upper = np.linalg.norm(rest[elbows] - rest[shoulders], axis=-1)
    lower = np.linalg.norm(rest[wrists] - rest[elbows], axis=-1)
    elbow_goal = shoulder_goal + upper[None, :, None] * unit(source[:, ELBOWS] - source[:, SHOULDERS])
    wrist_goal = elbow_goal + lower[None, :, None] * unit(source[:, WRISTS] - source[:, ELBOWS])

    arms = gaussian_filter1d(np.concatenate((elbow_goal, wrist_goal), axis=1), .7, axis=0)
    targets = np.concatenate((root_goal[:, None], knee_goal, ankle_goal, arms), axis=1)
    return [pelvis, *knees, *ankles, *elbows, *wrists], targets, torso_rotation, root_rotation


def retarget(model, joints, contacts, fps):
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if model.nq != 36 or model.nv != 35 or len(names) != 29:
        raise ValueError("Use the 29-DoF Unitree G1 model with a floating base")

    data = mujoco.MjData(model)
    home = model.key("stand").qpos.copy()
    data.qpos[:] = home
    mujoco.mj_forward(model, data)
    ankles = body_ids(model, "ankle_roll")
    torso = model.body("torso_link").id
    foot_geoms = [np.flatnonzero(
        (model.geom_bodyid == ankle) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    ) for ankle in ankles]
    bodies, targets, torso_rotation, root_rotation = motion_targets(model, data, joints, ankles, foot_geoms)

    coords = np.r_[0:3, 7:model.nq]
    dofs = np.r_[0:3, 6:model.nv]
    limits = model.jnt_range[1:]
    jacp = np.empty((3, model.nv))
    jacr = np.empty_like(jacp)
    initial = home[coords]
    regularization = np.r_[np.zeros(3), np.full(29, .002)]
    temporal = np.r_[np.full(3, .035), np.full(29, .015)]
    damping = np.diag(regularization + temporal + .002)
    trajectory = np.empty((len(joints), model.nq), dtype=np.float32)
    actual_ankles = np.empty((len(joints), 2, 3))
    floor = np.empty(len(joints))

    for frame, target in enumerate(targets):
        quat = Rotation.from_matrix(root_rotation[frame]).as_quat()
        data.qpos[3:7] = quat[[3, 0, 1, 2]]
        foot_rotation = root_rotation[frame]
        previous = data.qpos[coords].copy()
        foot_weight = np.where(contacts[frame], 4.0, 2.2)
        weights = [1.5, .58, .58, *foot_weight, .82, .82, 1., 1.]
        orient = [(torso, torso_rotation[frame], .22), *(
            (ankle, foot_rotation, .44 if planted else .25)
            for ankle, planted in zip(ankles, contacts[frame])
        )]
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
            data.qpos[coords] += np.clip(delta, -.20, .20)
            data.qpos[7:] = np.clip(data.qpos[7:], limits[:, 0], limits[:, 1])

        mujoco.mj_kinematics(model, data)
        bottom = min((data.geom_xpos[g, 2] - model.geom_size[g, 0]).min() for g in foot_geoms)
        # Keep contact spheres above the preview floor after the least-squares solve.
        lift = max(0., -bottom)
        data.qpos[2] += lift
        actual_ankles[frame] = data.xpos[ankles] + (0., 0., lift)
        floor[frame] = bottom + lift
        trajectory[frame] = data.qpos

    stance_error = np.linalg.norm(actual_ankles - targets[:, 3:5], axis=-1)[contacts]
    planted = contacts[1:] & contacts[:-1]
    slide = np.linalg.norm(np.diff(actual_ankles[..., :2], axis=0), axis=-1)[planted]
    speeds = np.abs(np.diff(trajectory[:, 7:], axis=0)) * fps
    quality = {
        "frames": len(joints),
        "fps": fps,
        "joint_count": len(names),
        "stance_ankle_error_p95_m": float(np.quantile(stance_error, .95)) if stance_error.size else None,
        "stance_horizontal_step_p95_m": float(np.quantile(slide, .95)) if slide.size else None,
        "min_contact_sphere_height_m": float(floor.min()),
        "joint_speed_p99_rad_s": float(np.quantile(speeds, .99)),
    }
    return trajectory, names, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Output directory from inference.process_turns")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="29-DoF G1 MuJoCo scene")
    args = parser.parse_args()
    source = args.result.resolve()
    contacts_path = source / "motion/foot_contacts.npy"
    if not contacts_path.is_file():
        parser.error("missing motion/foot_contacts.npy; run python -m inference.process_turns first")
    metrics = json.loads((source / "metrics.json").read_text())
    joints = np.load(source / "motion/joints.npy")
    contacts = np.load(contacts_path)
    fps = metrics["fps"]
    model = mujoco.MjModel.from_xml_path(str(args.model))
    trajectory, names, quality = retarget(model, joints, contacts, fps)
    output = source / "g1"
    output.mkdir(exist_ok=True)
    np.savez_compressed(output / "motion.npz", qpos=trajectory, joint_names=names,
                        fps=fps, foot_contacts=contacts)
    (output / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    print(json.dumps(quality), flush=True)
    render_preview(model, trajectory, fps, Path(metrics["audio_file"]), output / "preview.mp4")
    print(output)


if __name__ == "__main__":
    main()
