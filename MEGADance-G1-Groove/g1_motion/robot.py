"""Robot geometry and shared motion filters for the rubber-hand G1."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "unitree_g1" / "scene.xml"
ANKLES = [7, 13]  # left/right ankle_roll_link in the bundled model


def robot(scene=DEFAULT_MODEL):
    """Include the visual-only rubber hands when testing for self-contact."""
    # Loading from bytes also works from Unicode checkout paths on Windows.
    folder = scene.parent
    spec = mujoco.MjSpec.from_string(
        scene.read_text(encoding="utf-8"),
        include={"g1.xml": (folder / "g1.xml").read_bytes()},
        assets={p.name: p.read_bytes() for p in (folder / "assets").glob("*.STL")},
    )
    for geom in spec.geoms:
        if geom.meshname.endswith("_rubber_hand"):
            geom.contype = geom.conaffinity = 1
    return spec.compile()


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10 + x * (-15 + 6 * x))


def soften(x, fps, max_speed):
    """Zero-phase fit. Penalize jerk everywhere, excess speed only near fast strokes."""
    n = len(x)
    diff = diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), format="csr")
    jerk = diags([-1.0, 3.0, -3.0, 1.0], [0, 1, 2, 3], shape=(n - 3, n)) * (fps / 30) ** 3
    system = eye(n, format="csr") + 7 * (jerk.T @ jerk)
    y = spsolve(system, x).reshape(x.shape)
    for j in range(x.shape[1]):
        cap = max_speed / fps
        weight = np.zeros(n - 1)
        for _ in range(5):
            excess = np.abs(np.diff(y[:, j])) / cap - 1
            if excess.max() < 0.015:
                break
            weight += 5 * smooth(np.maximum(excess, 0), 1.3)
            y[:, j] = spsolve(system + diff.T @ diags(weight) @ diff, x[:, j])
    return y


def local_ankles(model, source):
    data = mujoco.MjData(model)
    tracks = np.empty((len(source), 2, 3))
    for i, pose in enumerate(source):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        tracks[i] = (data.xpos[ANKLES] - pose[:3]) @ data.xmat[1].reshape(3, 3)
    return tracks
