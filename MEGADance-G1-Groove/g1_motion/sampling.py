"""Convert frame rates without changing the music clock or cutting the last pose."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp


def resample(q, fps, rate):
    """Use shape-preserving interpolation on coordinates and shortest arcs on SO(3)."""
    times = np.arange(len(q)) / fps
    sample = np.minimum(np.arange(round(len(q) * rate / fps)) / rate, times[-1])
    out = PchipInterpolator(times, q)(sample)
    rotations = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    out[:, 3:7] = Slerp(times, rotations)(sample).as_quat(scalar_first=True)
    return out
