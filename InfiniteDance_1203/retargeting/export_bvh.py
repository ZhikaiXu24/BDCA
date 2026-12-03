"""Export a saved 29-DoF G1 trajectory as a BVH animation."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import DEFAULT_MODEL


# MuJoCo +X forward, +Z up -> BVH -Z forward, +Y up. Lengths stay in meters.
BVH_AXES = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
ROTATION_ORDER = "XYZ"


def bvh_poses(model, qpos, root):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    rest_positions = data.xpos.copy()
    rest_rotations = data.xmat.reshape(-1, 3, 3).copy()
    parents = model.body_parentid
    offsets = (rest_positions - rest_positions[parents]) @ BVH_AXES.T

    translations = np.empty((len(qpos), 3))
    local_rotations = np.empty((len(qpos), model.nbody, 3, 3))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        translations[frame] = BVH_AXES @ data.xpos[root]
        # Give the BVH joints common axes in the neutral pose.
        world = BVH_AXES @ data.xmat.reshape(-1, 3, 3) @ rest_rotations.swapaxes(1, 2) @ BVH_AXES.T
        local_rotations[frame] = world[parents].swapaxes(1, 2) @ world

    angles = Rotation.from_matrix(local_rotations.reshape(-1, 3, 3)).as_euler(ROTATION_ORDER)
    angles = np.rad2deg(np.unwrap(angles.reshape(len(qpos), model.nbody, 3), axis=0))
    return offsets, rest_rotations, translations, angles


def write_bvh(output, model, qpos, fps):
    root = model.body("pelvis").id
    offsets, rest_rotations, translations, angles = bvh_poses(model, qpos, root)
    offsets[root] = 0
    children = [[] for _ in range(model.nbody)]
    for body, parent in enumerate(model.body_parentid[1:], start=1):
        children[parent].append(body)
    nodes = []
    rotation_channels = " ".join(f"{axis}rotation" for axis in ROTATION_ORDER)

    def add_joint(file, body, depth):
        indent = "  " * depth
        is_root = body == root
        joint = model.body_jntadr[body]
        name = model.body(body).name if is_root or joint < 0 else model.joint(joint).name
        label = "ROOT" if is_root else "JOINT"
        file.write(f"{indent}{label} {name}\n{indent}{{\n")
        file.write(f"{indent}  OFFSET " + " ".join(f"{v:.9f}" for v in offsets[body]) + "\n")
        channels = f"6 Xposition Yposition Zposition {rotation_channels}" if is_root else f"3 {rotation_channels}"
        file.write(f"{indent}  CHANNELS {channels}\n")
        nodes.append(body)
        for child in children[body]:
            add_joint(file, child, depth + 1)
        if not children[body]:
            # End sites show the G1 toes and hand tips in skeleton viewers.
            tip = (0.10, 0, -0.03) if model.body(body).name.endswith("_ankle_roll_link") else (0.08, 0, 0)
            endpoint = BVH_AXES @ rest_rotations[body] @ tip
            file.write(f"{indent}  End Site\n{indent}  {{\n")
            file.write(f"{indent}    OFFSET " + " ".join(f"{v:.9f}" for v in endpoint) + "\n")
            file.write(f"{indent}  }}\n")
        file.write(f"{indent}}}\n")

    with output.open("w", encoding="ascii", newline="\n") as file:
        file.write("HIERARCHY\n")
        add_joint(file, root, 0)
        file.write(f"MOTION\nFrames: {len(qpos)}\nFrame Time: {1 / fps:.12f}\n")
        channels = np.column_stack((translations, angles[:, nodes].reshape(len(qpos), -1)))
        np.savetxt(file, channels, fmt="%.8f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion", type=Path, help="saved G1 motion.npz")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="29-DoF G1 MuJoCo scene")
    parser.add_argument("--output", type=Path, help="BVH path, default: next to the source NPZ")
    args = parser.parse_args()
    output = args.output or args.motion.with_suffix(".bvh")
    model = mujoco.MjModel.from_xml_path(str(args.model))
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    with np.load(args.motion, allow_pickle=False) as motion:
        if len(joint_names) != 29 or motion["joint_names"].tolist() != joint_names:
            raise ValueError("The source joint order must match the 29-DoF G1 model")
        write_bvh(output, model, motion["qpos"], int(motion["fps"]))
    print(output.resolve())


if __name__ == "__main__":
    main()
