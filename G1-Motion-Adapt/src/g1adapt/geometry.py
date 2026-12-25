"""Geometry-only reference corrections, never applied to the physics rollout."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .model import model, soles, window
from .risk import envelope, smooth


@lru_cache(maxsize=1)
def _proximity_model():
    # This separate FK instance uses inflated broad-phase pairs for detection only.
    m = model()
    m.geom_margin[m.geom_bodyid != 0] = 0.013
    return m


def collision_fix(q, level, iterations=3):
    """Least-norm joint corrections for near self-contact; no changes to world base.
    Normal projections at MuJoCo contact points, support/waist regularization,
    and a symmetric movement envelope for temporal continuity.
    """
    m = _proximity_model()
    d = mj.MjData(m)
    limits = m.jnt_range[1:]
    prev = q[:, 7:].copy()
    jp = np.empty((3, 35))
    jq = np.empty_like(jp)
    # Prefer shoulder/elbow changes over displacing the planted leg.
    weights = np.array(
        [0.16, 0.23, 0.09, 0.14, 0.02, 0.02] * 2
        + [0.09, 0.065, 0.065]
        + [1.0, 1.7, 0.65, 1.1, 0.08, 0.08, 0.08] * 2
    )
    margin = min(0.019, 0.009 + 0.006 * level)
    stats = []
    rows = np.arange(len(q))
    for step in range(iterations):
        correction = np.zeros_like(prev)
        bad = []
        worst = 0.0
        for i in rows:
            d.qpos[:] = q[i]
            mj.mj_fwdPosition(m, d)
            candidates = []
            for c in d.contact:
                g, h = c.geom
                a = m.geom_bodyid[g]
                b = m.geom_bodyid[h]
                if a == 0 or b == 0 or c.dist >= margin:
                    continue
                mj.mj_jac(m, d, jp, None, c.pos, a)
                mj.mj_jac(m, d, jq, None, c.pos, b)
                J = c.frame[:3] @ (jq[:, 6:] - jp[:, 6:])
                w = weights.copy()
                if not np.any(abs(J[15:]) > 1.0e-6):
                    w[:12] *= 5.0
                den = (J * w) @ J + 0.002
                candidates.append((c.dist, J * w / den, J))
                worst = min(worst, c.dist)
            if not candidates:
                continue
            bad.append(i)
            x = correction[i]
            for _ in range(2):
                for dist, direction, J in sorted(candidates, key=lambda v: v[0]):
                    x += direction * max(margin - dist - J @ x, 0.0)
        stats.append((len(bad), round(float(-worst), 5)))
        if not bad:
            break
        # Phase-symmetric local dilation preserves brief interventions.
        pos = maximum_filter1d(np.maximum(correction, 0), 5, axis=0)
        neg = minimum_filter1d(np.minimum(correction, 0), 5, axis=0)
        delta = smooth((pos + neg) * 0.73 + correction * 0.27, 0.045)
        bound = np.array([0.11, 0.14, 0.1, 0.1, 0.07, 0.05] * 2 + [0.07] * 3 + [0.21] * 7 * 2)
        q[:, 7:] = np.clip(
            prev + np.clip(q[:, 7:] - prev + delta, -bound, bound), limits[:, 0], limits[:, 1]
        )
        rows = np.unique(np.clip(np.add.outer(bad, np.arange(-8, 9)), 0, len(q) - 1))
    return stats


def toe_clearance(q, old_height, jump, cancel):
    """Reduce below-ground support excursions without flattening authentic takeoffs."""
    h = soles(q).min(1)
    dz = np.clip(-0.0015 - h, 0, 0.08)
    # Use a smooth upper envelope near the ground, leave remote flight untouched.
    dz = smooth(maximum_filter1d(dz, 3), 0.023)
    q[:, 2] += dz
    h = h + dz
    if cancel:
        near = envelope(jump, 0.25, 0.09)
        w = np.maximum(window(near, 0.03, 0.36), window(h, 0.016, 0.039))
        # Project a low stance and preserve coordinated knee motion.
        q[:, 2] -= smooth(np.maximum(0.0, h - 0.001) * w, 0.022)
    else:
        q[:, 2] -= smooth(
            np.maximum(h - 0.006, 0) * (1 - jump) * window(h, 0.006, 0.027) * 0.55, 0.042
        )
