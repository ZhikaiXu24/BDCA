"""Run V4 on raw, upright 30 Hz G1 poses, without retiming the music."""

import numpy as np

from g1_motion.check import foot_report
from g1_motion.ground import ground
from g1_motion.local import repair


def process(model, raw, fps=30):
    if fps != 30 or len(raw) < 16:
        raise ValueError("Expected a 30 fps motion of at least 16 frames")
    q, stance = ground(model, repair(model, raw, fps), fps)
    info = {
        "feet_original": foot_report(model, raw, stance, fps),
        "feet_edited": foot_report(model, q, stance, fps),
    }
    yaw = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
    return q, {
        "peak_yaw_deg_per_frame": round(np.rad2deg(abs(np.diff(yaw)).max()), 3),
        "peak_joint_rad_s": round(abs(np.diff(q[:, 7:], axis=0)).max() * fps, 3),
        **info,
        "waist_unchanged_frames": int((raw[:, 19:22] == q[:, 19:22]).all(axis=1).sum()),
        "total_frames": len(raw),
    }
