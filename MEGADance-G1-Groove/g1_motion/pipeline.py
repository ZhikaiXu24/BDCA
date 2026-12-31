"""Edit raw, upright 30 Hz G1 poses, without retiming the music."""

import numpy as np
from scipy.spatial.transform import Rotation

from g1_motion.check import foot_report
from g1_motion.expression import music_accents
from g1_motion.groove import DEFAULT, trim_path
from g1_motion.ground import ground
from g1_motion.local import repair


def process(model, raw, fps=30, settings=DEFAULT, audio=None):
    """Edit the reference only, without pilot correction or screening."""
    q, stance = edit(model, raw, fps, settings, audio)
    return q, describe(model, raw, q, stance, fps)


def edit(model, raw, fps, settings, audio=None):
    if fps != 30 or len(raw) < 16:
        raise ValueError("Expected a 30 fps motion of at least 16 frames")
    q = repair(model, raw, fps, settings)
    trim_path(q, fps)
    music = music_accents(audio, len(q), fps) if settings.expression != "off" else None
    return ground(model, q, fps, settings, music)


def describe(model, raw, q, stance, fps):
    info = {
        "feet_original": foot_report(model, raw, stance, fps),
        "feet_edited": foot_report(model, q, stance, fps),
    }
    yaw = np.unwrap(Rotation.from_quat(q[:, 3:7], scalar_first=True).as_euler("ZYX")[:, 0])
    return {
        "peak_yaw_deg_per_frame": round(np.rad2deg(abs(np.diff(yaw)).max()), 3),
        "peak_joint_rad_s": round(abs(np.diff(q[:, 7:], axis=0)).max() * fps, 3),
        **info,
        "waist_unchanged_frames": int((raw[:, 19:22] == q[:, 19:22]).all(axis=1).sum()),
        "total_frames": len(raw),
    }
