"""Reference-space motion adaptation. No tracker parameter is edited."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation as R

from .geometry import collision_fix, toe_clearance
from .model import (
    HOME,
    check_q,
    export,
    fkmodel,
    read_motion,
    report,
    rot,
    soles,
    window,
    yaw,
)
from .risk import GROUPS, SIDES, analyze, describe, smooth, envelope, turns

MODES = ("light", "medium", "strong")
CHOICES = ("auto", "preserve", "reduce", "remove")


@dataclass(frozen=True)
class Settings:
    mode: str = "medium"
    turning: str = "auto"
    jumping: str = "auto"
    high_kick: str = "auto"
    deep_squat: str = "auto"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(self.mode)
        for k in ["turning", "jumping", "high_kick", "deep_squat"]:
            if getattr(self, k) not in CHOICES:
                raise ValueError(k)


def amount(policy, level, normal, force, replace):
    return dict(auto=level * normal, preserve=0.0, reduce=force, remove=replace)[policy]


def bandwidth(x, seconds, weight):
    """Blend with symmetric multiframe trend. Changes vanish outside risk windows."""
    w = np.asarray(weight)
    if w.ndim == 1 and x.ndim == 2:
        w = w[:, None]
    return x + (smooth(x, seconds) - x) * w


def heading_plan(y, events, sig, cfg, strength):
    """Remove accumulated rotation; keep short expressive accents and later path heading."""
    edited = y.copy()
    cancel = np.zeros_like(y)
    if cfg.turning in ("remove", "reduce"):
        low = smooth(y, 0.115)
        for a, b, d in events:
            # Preserve small pre/post accents around a roughly complete revolution.
            amount_rad = d
            k = round(d / (2 * np.pi))
            if k and abs(k * 2 * np.pi - d) < np.deg2rad(65):
                amount_rad = k * 2 * np.pi
            start, end = low[a], low[b - 1]
            progress = np.zeros_like(y)
            progress[a:b] = np.clip((low[a:b] - start) / (end - start), 0.0, 1.0)
            progress[b:] = 1
            cancel += smooth(progress, 0.042) * amount_rad
        cancel *= 1.0 if cfg.turning == "remove" else 0.5
        edited -= cancel
    # Local zero-phase redistribution of high yaw rates without cutting endpoints.
    if cfg.turning == "auto":
        edited = bandwidth(
            edited, 0.070 + 0.044 * strength, np.minimum(0.88, strength * sig["turn"] * 0.55)
        )
    edited = bandwidth(edited, 0.042, sig["spin"] * 0.53)
    return edited, cancel


def support_shift(oldfoot, newfoot, theta, activation):
    """Horizontal pelvis offset from a tridiagonal contact-velocity fit.

    Penalize horizontal velocity of stance material points, but keep a
    pointwise position prior; the correction cannot integrate unboundedly.
    """
    n = len(newfoot)
    # Weight all nearby sole-capsule tips, reducing influence of toe swing.
    h = oldfoot[:, :, :, 2]
    conf = 1 - window(np.maximum(h[:-1], h[1:]), 0.013, 0.048)
    conf *= np.minimum(activation[1:], activation[:-1])[:, None, None]
    vel = np.diff(newfoot[..., :2], axis=0)
    drift = np.diff(oldfoot[..., :2], axis=0)
    angle = 0.5 * (theta[:-1] + theta[1:])
    co = np.cos(angle)
    si = np.sin(angle)
    g = np.stack([co, -si, si, co], 1).reshape(-1, 2, 2)
    expected = np.einsum("tij,tfkj->tfki", g, drift)
    # Favor fixed support. Keep some travel for rolling/sliding steps.
    dv = (0.2 * expected - vel) * conf[..., None]
    stiffness = 54.0 / conf.shape[-1]
    b = dv.sum(axis=(1, 2)) * stiffness
    w = conf.sum(axis=(1, 2)) * stiffness
    rhs = np.zeros((n, 2))
    rhs[1:] += b
    rhs[:-1] -= b
    ab = np.zeros((2, n))
    ab[0] = 1.0
    ab[0, 1:] += w
    ab[0, :-1] += w
    ab[1, :-1] = -w
    delta = solveh_banded(ab, rhs, lower=True)
    return smooth(0.08 * np.tanh(delta / 0.08), 0.028)


def additional_turns(q, actual):
    """Map unhandled realized turns to distinct source intervals with matching direction."""
    original = yaw(q)
    occupied = turns(original)
    low = smooth(original, 0.115)
    extra = []
    for a, b, d in turns(yaw(actual)):
        if any(max(a, i) < min(b, j) for i, j, _ in occupied + extra):
            continue
        arc = low[b - 1] - low[a]
        if abs(arc) >= np.deg2rad(45) and np.sign(arc) == np.sign(d):
            extra.append((a, b, arc))
    return extra


def adapt(q, cfg=Settings(), *, extra_turns=()):
    check_q(q)
    q = np.array(q, dtype=float, copy=True)
    risk = analyze(q)
    sig = risk["signals"]
    if extra_turns:
        if cfg.turning != "remove":
            raise ValueError("Extra cancellation requires explicitly requested turn removal")
        events = np.zeros(len(q))
        risk["turns"] = sorted(risk["turns"] + list(extra_turns))
        for a, b, _ in risk["turns"]:
            events[a:b] = 1.0
        sig["turn"] = envelope(events, 0.18, 0.08)
    level = (0.40, 1.0, 1.60)[MODES.index(cfg.mode)]
    out = q.copy()
    joints = out[:, 7:]
    turn = sig["turn"]
    jump = sig["jump"]
    deep = sig["deep"]
    kick = np.stack([sig[s + "_lift"] for s in SIDES], axis=1)
    k = kick.max(axis=1)
    lift = kick * amount(cfg.high_kick, level, 0.18, 0.38, 0.84)
    squat = deep * amount(cfg.deep_squat, level, 0.18, 0.43, 0.71)
    hop = jump * amount(cfg.jumping, level, 0.15, 0.42, 0.64)
    pivot = turn * float(cfg.turning in ("auto", "preserve"))
    removal = turn * dict(preserve=0, auto=0, reduce=0.5, remove=1)[cfg.turning]
    base = np.maximum.reduce([sig["base_fast"], sig["base_jerk"], sig["spin"], sig["lean"]])
    active = np.maximum.reduce(
        [base, hop, k, sig["wide"], deep, turn, sig["left_leg_fast"], sig["right_leg_fast"]]
    )
    # Angular edits are coordinated in the moving yaw frame.
    y = yaw(q)
    edited, _ = heading_plan(y, risk["turns"], sig, cfg, level)
    local = R.from_euler("z", -y) * rot(q)
    rv = local.as_rotvec()
    lean = np.clip(level * 0.20 * sig["lean"] + 0.14 * removal + 0.22 * lift.max(1), 0, 0.64)
    rv *= 1 - lean[:, None]
    rv = bandwidth(rv, 0.042 + 0.022 * level, np.minimum(1, base * 0.9 + 0.3 * active))
    out[:, 3:7] = (R.from_euler("z", edited) * R.from_rotvec(rv)).as_quat(scalar_first=True)
    for name, idx in GROUPS.items():
        fast = sig[name + "_fast"]
        at_limit = sig[name + "_rom"]
        influence = np.maximum(fast, at_limit * 0.42)
        if name.endswith("arm"):
            amps = level * (0.048 * fast + 0.035 * at_limit)
            dt = 0.033 + 0.024 * level
        elif name.endswith("leg"):
            s = int(name.startswith("right"))
            amps = level * (0.060 * fast + 0.036 * at_limit + 0.056 * sig["wide"])
            amps = (
                amps * (1 - pivot * 0.52)
                + lift[:, s]
                + 0.13 * lift[:, 1 - s]
                + squat
                + hop * 0.38 * (1 - pivot * 0.93)
                + 0.30 * removal
            )
            influence = np.maximum.reduce([influence, active, jump])
            dt = 0.031 + 0.019 * level
            influence *= 1 - 0.33 * pivot
        else:
            amps = level * (0.07 * fast + 0.06 * at_limit + 0.095 * sig["lean"]) + 0.16 * removal
            influence = np.maximum(influence, base)
            dt = 0.03 + 0.022 * level
        x = joints[:, idx]
        x -= (x - HOME[idx]) * np.clip(amps, 0, 0.90)[:, None]
        # Apply strong attenuation to brief IK branch changes, not whole gestures.
        x[:] = bandwidth(x, dt, np.minimum(1.0, influence * (0.86 + 0.22 * level)))
    # Step substitution. Ease crossed pivot steps towards a two-foot weight shift.
    for side in range(2):
        start = 6 * side
        w = removal
        sign = 1 - 2 * side
        joints[:, start + 1] += sign * 0.055 * w
        joints[:, start + 2] *= 1 - 0.42 * w
        joints[:, start + 5] *= 1 - 0.28 * w
        if cfg.jumping == "remove":
            # Bend both knees/hips at the launch instead of rotating on the toes.
            wj = (jump * (1 - pivot * 0.94))[:, None] * np.array(
                [0.38, 0.15, 0.07, 0.36, 0.49, 0.28]
            )
            joints[:, start : start + 6] += (
                HOME[start : start + 6] - joints[:, start : start + 6]
            ) * wj
    # A short lever arm can hide large wrist errors in position-only costs.
    wrist = [20, 21, 27, 28]
    w = joints[:, wrist]
    joints[:, wrist] = w - (w - 0.58 * np.tanh(w / 0.58)) * min(0.94, 0.62 * level)
    limits = fkmodel().jnt_range[1:]
    joints[:] = np.clip(joints, limits[:, 0], limits[:, 1])
    risk["geometry_repairs"] = collision_fix(out, level)
    # Transform travel increments, never rotate positions around the world origin.
    step = np.diff(q[:, :2], axis=0)
    heading_change = edited - y
    delta = 0.5 * (heading_change[1:] + heading_change[:-1])
    c, s = np.cos(delta), np.sin(delta)
    step = np.stack([step[:, 0] * c - step[:, 1] * s, step[:, 1] * c + step[:, 0] * s], axis=-1)
    out[1:, :2] = out[:1, :2] + np.cumsum(step, axis=0)
    out[:, :2] = bandwidth(out[:, :2], 0.047 + 0.022 * level, np.minimum(1.0, active * 1.3))
    old = soles(q, points=True)
    new = soles(out, points=True)
    out[:, :2] += support_shift(old, new, heading_change, np.minimum(1.0, active * level))
    out[:, :2] -= out[:1, :2].copy() - q[:1, :2]
    old_height = old[..., 2].min((1, 2))
    new_height = new[..., 2].min((1, 2))
    # Retain genuine flight while easing depth errors and supporting edits.
    want = old_height * (1 - hop)
    if cfg.jumping == "remove":
        want *= 1 - np.clip(jump * 3.0, 0, 1)
    want = want + (np.clip(want, -0.003, 0.002) - want) * np.clip(active * 0.70, 0, 1) * (1 - jump)
    amount_z = np.maximum.reduce(
        [active, np.clip(hop * 6, 0, 1), np.clip(squat * 4, 0, 1), np.clip(k * 3, 0, 1)]
    )
    out[:, 2] += smooth((want - new_height) * amount_z, 0.033)
    out[:, 2] = bandwidth(out[:, 2], 0.034 + 0.012 * level, active * 0.78)
    toe_clearance(out, old_height, jump, cfg.jumping == "remove")
    return check_q(out), risk


def process(path, dest, cfg):
    q = read_motion(path)
    out, r = adapt(q, cfg)
    meta = describe(q, r)
    meta.update(
        geometry_repairs=r["geometry_repairs"],
        settings=asdict(cfg),
        change_p95_deg=np.rad2deg(np.percentile(abs(q[:, 7:] - out[:, 7:]), 95, axis=0)),
    )
    export(dest, out)
    report(Path(dest).with_suffix(".events.json"), meta)
    return out
