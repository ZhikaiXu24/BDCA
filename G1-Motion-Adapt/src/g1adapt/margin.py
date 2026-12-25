"""Optional second-stage local edits using an ensemble of actual joint travels.

The fit set is separate from the audit-only interaction and transfer matrices.
Do not interpret a clean fit matrix as evidence of safety.
"""

import numpy as np
from .model import HOME, check_q, fkmodel, soles, window
from .geometry import collision_fix
from .risk import GROUPS, envelope, smooth


def reserve_margin(q, closest, fraction):
    """Ease motion near a realized limit, proportional to fraction of joint travel.

    closest is the smallest measured distance to either end at each joint and
    each control interval, minimized across all physics substeps and fit runs.
    """
    if not 0 < fraction <= 0.1:
        raise ValueError("fraction must be in (0, 0.1]")
    limits = fkmodel().jnt_range[1:]
    span = np.ptp(limits, axis=1)
    if closest.shape != q[:, 7:].shape or not np.isfinite(closest).all():
        raise ValueError("Need matched finite joint margins")
    risk = 1 - window(closest / span, 0, fraction)
    g = envelope(risk, 0.34, 0.085)
    result = q.copy()
    j = result[:, 7:]
    for name, sl in GROUPS.items():
        impact = g[:, sl]
        collective = impact.max(1)[:, None]
        weight = impact * 0.65 + collective * 0.35
        if name.endswith("leg"):
            # Ease the chain as a whole. Do not pivot on an isolated ankle correction.
            weight = np.maximum(weight, 0.18 * g[:, :12].max(1)[:, None])
            weight = np.maximum(weight, 0.67 * collective)
        rest = HOME[sl] - j[:, sl]
        trend = smooth(j[:, sl], 0.074) - j[:, sl]
        j[:, sl] += np.clip((0.17 * rest + 0.32 * trend) * weight, -0.16, 0.16)
    j[:] = np.clip(j, limits[:, 0], limits[:, 1])
    if not np.any(g > 0):
        return check_q(q.copy()), g
    # Keep unrelated time windows unchanged, including the original foot clearance.
    active = envelope(g.max(1), 0.21, 0.065)
    projected = result.copy()
    collision_fix(projected, 1.0, iterations=1)
    j[:] += (projected[:, 7:] - j) * active[:, None]
    dz = soles(q).min(1) - soles(result).min(1)
    result[:, 2] += smooth(dz, 0.032)
    return check_q(result), g


def export_local(source, path, new):
    """Keep *all* original channels at untouched poses, including earlier float32 samples.

    Re-exporting identical poses from rounded states can perturb upstream derivative
    and FK channels before a local edit. Restore those bytes outside the dependency
    stencil, and preserve the root quaternion during purely joint-space work.
    """
    from .model import export, read_motion
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if Path(path).exists():
        raise FileExistsError(path)
    orig = read_motion(source)
    if orig.shape != new.shape:
        raise ValueError("Frame count changed")
    if not np.array_equal(orig[:, 3:7], new[:, 3:7]):
        raise ValueError("Travel reserve cannot alter base attitude")
    changed = np.any(orig.astype(np.float32) != new.astype(np.float32), axis=1)
    stencil = changed.copy()
    stencil[1:] |= changed[:-1]
    stencil[:-1] |= changed[1:]
    with TemporaryDirectory(dir=Path(path).parent) as tmp:
        f = Path(tmp) / "derived.npz"
        export(f, new)
        with np.load(f, allow_pickle=False) as z:
            result = dict(z)
    with np.load(source, allow_pickle=False) as z:
        for key, x in result.items():
            if key == "fps":
                continue
            old = z[key]
            if old.shape != x.shape:
                raise ValueError("Reserve stage expects a project-native reference")
            active = stencil if "vel" in key else changed
            if key == "body_quat_w":
                x[np.sum(old * x, axis=2) < 0] *= -1
            x[~active] = old[~active]
            if key in ("body_quat_w", "body_ang_vel_w"):
                x[:, 0] = old[:, 0]
    np.savez_compressed(path, **result)
