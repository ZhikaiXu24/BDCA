"""Create a four-second 30 Hz G1 test input without weights or audio."""
from pathlib import Path

import numpy as np

from g1_motion.robot import robot


def main():
    model = robot()
    t = np.arange(120) / 30
    q = np.tile(model.key("stand").qpos, (len(t), 1))
    pulse = np.sin(2 * np.pi * t) * np.sin(np.pi * t / 4) ** 2
    for side, sign in (("left", 1), ("right", -1)):
        joint = model.joint(side + "_shoulder_pitch_joint")
        q[:, joint.qposadr[0]] += sign * 0.30 * pulse
    q[:, 2] += 0.022 * pulse
    names = [model.joint(i).name for i in range(1, model.njnt)]
    folder = Path("inputs/sample")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "motion.npz").open("xb") as f:
        np.savez(f, qpos=q, joint_names=names, fps=30)


if __name__ == "__main__":
    main()
