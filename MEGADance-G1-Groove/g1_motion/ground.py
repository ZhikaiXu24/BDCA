"""Fit G1 support feet on the original timeline while retaining the dancer's phrasing."""

from itertools import pairwise

import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d
from scipy.signal import find_peaks
from scipy.sparse import bsr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from scipy.special import expit

from g1_motion.clearance import separate
from g1_motion.expression import enhance
from g1_motion.groove import DEFAULT, V5, prepare_spin, takeoff
from g1_motion.robot import ANKLES, ease, smooth


def support(feet, fps):
    """Decode double, right and left stance. Absolute floor height is unreliable."""
    height = feet[:, :, 2]
    gap = height - height.min(axis=1, keepdims=True)
    speed = np.linalg.norm(np.gradient(smooth(feet[:, :, :2], fps * 0.055), axis=0), axis=2) * fps
    # A low foot crossing the floor quickly also needs a chance to step.
    evidence = smooth(gap, fps * 0.04) / 0.021 + np.minimum(speed / 0.325, 2.2)
    cost = np.c_[np.zeros(len(feet)), 1 - evidence]
    states = np.array([[True, True], [False, True], [True, False]])
    switch = np.array([[0, 1, 1], [1, 0, 2.3], [1, 2.3, 0]]) * (0.047 * fps)
    back = np.zeros_like(cost, dtype=int)
    score = cost[0]
    for i in range(1, len(cost)):
        route = score[:, None] + switch
        back[i] = route.argmin(axis=0)
        score = route.min(axis=0) + cost[i]
    path = np.empty(len(feet), dtype=int)
    path[-1] = score.argmin()
    for i in range(len(path) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    stance = states[path]
    # A low shuffle may never cross the lift threshold. Keep its direction and
    # stagger the feet when a wide stance closes from both sides at once.
    span = round(0.23 * fps)
    xy = smooth(feet[:, :, :2], 0.052 * fps)
    travel = np.linalg.norm(xy[2 * span :] - xy[: -2 * span], axis=2)
    peaks = find_peaks(travel.max(1), height=0.092, distance=2 * span)[0]
    for peak in peaks:
        # Lead into a simultaneous close so the second foot lands near the source accent.
        both = travel[peak].min() > 0.08
        i = max(0, peak - round(0.066 * fps)) if both else peak
        if not stance[i : i + 2 * span + 1].all():
            continue
        side = travel[peak].argmax()
        if both:
            stance[i : i + span, side] = False
            stance[i + span + 1 : i + 2 * span + 1, 1 - side] = False
        else:
            stance[i + 1 : i + 2 * span, side] = False
    return stance


def foot_width(feet, blocks, yaw, height, h, b, pivot=None):
    """Four sphere contacts do not cover the middle of each shoe. Leave room for both soles."""
    lateral = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    offset = feet[:, :, 5] - yaw[:, None]
    center = np.einsum("ntd,nd->nt", feet[:, :, :2], lateral)
    jac = np.einsum("ntdk,nd->ntk", blocks[:, :, :2], lateral)
    # Use pelvis heading as the reference. Let the feet cross during high kicks.
    space = 0.094 - 0.22 * ease((height - 0.086) / 0.142)
    if pivot is not None:
        # A turning cross-step needs space for the second foot to come through.
        space += pivot * (0.083 + 0.165 * ease((height - 0.086) / 0.142))
    for left in (-0.05, 0.12):
        for right in (-0.05, 0.12):
            ends = center + [left, right] * np.sin(offset)
            grad = jac + ([left, right] * np.cos(offset))[:, :, None] * blocks[:, :, 5]
            gap = (space - ends[:, 0] + ends[:, 1]) / 0.005
            j = (350 * expit(gap))[:, None] * (grad[:, 0] - grad[:, 1])
            h += j[:, :, None] * j[:, None, :]
            b += (350 * np.logaddexp(0, gap) * 0.005)[:, None] * j


def leg_clearance(model, data, jac, cols, h, b):
    """Account for leg contacts in the stance solve so the final pass needn't move a foot."""
    for contact in data.contact:
        first, second = model.geom_bodyid[contact.geom]
        if not (2 <= min(first, second) <= 7 and 8 <= max(first, second) <= 13):
            continue
        normal = contact.frame[:3]
        grad = np.zeros(len(cols))
        for body, sign in ((first, -1), (second, 1)):
            mujoco.mj_jac(model, data, jac[:3], None, contact.pos, body)
            grad += sign * (normal @ jac[:3, cols])
        gap = (0.018 - contact.dist) / 0.003
        j = 610 * expit(gap) * grad
        h += np.outer(j, j)
        b += 610 * np.logaddexp(0, gap) * 0.003 * j


def kinematics(model, q, *, constraints=None, com=None):
    """World ankle xyz and roll/pitch/yaw, differentiated w.r.t. xyz, yaw and both legs."""
    data = mujoco.MjData(model)
    cols = np.r_[0:3, 5:18]
    jac = np.empty((6, model.nv))
    feet = np.empty((len(q), 2, 6))
    rot = np.empty((len(q), 2, 3, 3))
    blocks = np.empty((len(q), 2, 6, len(cols)))
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model, data)
        if constraints is not None:
            h, b = constraints
            leg_clearance(model, data, jac, cols, h[i], b[i])
        if com is not None:
            com[i] = data.subtree_com[1, :2]
        feet[i, :, :3] = data.xpos[ANKLES]
        rot[i] = data.xmat[ANKLES].reshape(2, 3, 3)
        for side, body in enumerate(ANKLES):
            mujoco.mj_jacBody(model, data, jac[:3], jac[3:], body)
            blocks[i, side] = jac[:, cols]
    feet[:, :, 3:] = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_euler("xyz").reshape(-1, 2, 3)
    pitch = feet[:, :, 4:5]
    yaw = feet[:, :, 5:6]
    wx, wy, wz = blocks[:, :, 3:].transpose(2, 0, 1, 3).copy()
    roll_rate = (np.cos(yaw) * wx + np.sin(yaw) * wy) / np.cos(pitch)
    blocks[:, :, 3] = roll_rate
    blocks[:, :, 4] = np.cos(yaw) * wy - np.sin(yaw) * wx
    blocks[:, :, 5] = wz + np.sin(pitch) * roll_rate
    return feet, blocks


def transfer(com, feet, stance, fps):
    """Nudge prolonged single support toward the dancer; short accents can pass through."""
    direction = np.stack((np.cos(feet[:, :, 5]), np.sin(feet[:, :, 5])), axis=2)
    middle = feet[:, :, :2] + 0.035 * direction
    offset = (com[:, None, :] - middle) * stance[:, :, None]
    offset[stance.all(1)] = 0
    length = np.linalg.norm(offset, axis=2, keepdims=True)
    offset *= np.clip(1 - 0.055 / np.maximum(length, 0.001), 0, 1)
    return smooth(offset, 0.125 * fps)


def tracks(q, feet, stance, fps, com, settings):
    """Keep the vertical accents relative to a moving estimate of the original floor."""
    yaw = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
    ref = np.column_stack((q[:, :3], yaw, q[:, 7:19]))
    floor = feet[:, :, 2].min(1) - 0.035
    # Estimate floor drift on a longer time scale than a squat or a rebound.
    ref[:, 2] -= smooth(floor, 0.73 * fps)
    deep = np.maximum(settings.squat_floor - ref[:, 2], 0)
    ref[:, 2] += smooth(deep * 0.80, 0.072 * fps)
    # If the legs would lock at a crest, lower the surrounding phrase together
    # so the knees can still articulate the beat instead of clipping the crest.
    high = np.maximum(ref[:, 2] - 0.773, 0)
    ref[:, 2] -= 0.82 * smooth(maximum_filter1d(high, round(0.64 * fps)), 0.15 * fps)
    # Close to extension, a small change in knee angle barely changes sole
    # height. Seed the fit with the bend of a two-link leg of length 0.63 m.
    shortening = smooth(q[:, 2] - floor - ref[:, 2], fps * 0.04)
    for hip in (4, 10):
        knee = ref[:, hip + 3]
        bend = np.sqrt(np.maximum(knee**2 + 8 * shortening / 0.63, 0.12**2))
        correction = 0.7 * (bend - knee) * (1 - ease((knee - 0.22) / 0.48))
        ref[:, hip] -= correction / 2
        ref[:, hip + 3] += correction
        ref[:, hip + 4] -= correction / 2
    goal = feet.copy()
    weight = 1.19 * transfer(com, feet, stance, fps)
    ref[:, :2] -= 0.21 * weight.sum(1)
    goal[:, :, :2] += 0.60 * weight
    gap = feet[:, :, 2] - floor[:, None] - 0.035
    # Round through toe-off and landing. Low traveling steps need a little clearance too.
    free = np.column_stack([distance_transform_edt(~s) for s in stance.T])
    arc = np.sin(np.minimum(free / (fps * 0.108), 1) * np.pi / 2) ** 2
    lift = np.maximum(gap * ease(free / (fps * 0.108)), settings.clearance(gap) * arc)
    flight = takeoff(floor, q[:, 2], fps, settings.jumping)
    goal[:, :, 2] = 0.0355 + lift
    goal[:, :, 3:5] *= arc[:, :, None]
    return ref, goal, flight


def replant(ref, goal, stance, spin, fps):
    """Split long single-support pivots without changing the heading or phrase duration."""
    yaw = ref[:, 3]
    angle = np.arctan2(np.sin(yaw), np.cos(yaw))
    left = np.column_stack((-np.sin(angle), np.cos(angle)))
    swinging = ~stance
    for foot in (0, 1):
        active = swinging[:, foot] & (spin > 0.03)
        edges = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
        for start, end in edges:
            sweep = abs(yaw[end - 1] - yaw[start])
            if sweep < np.deg2rad(108) or end - start < round(0.92 * fps):
                continue
            # An odd number of steps preserves the entry and exit support foot.
            count = 5 if sweep > np.deg2rad(234) else 3
            cuts = np.linspace(start, end, count + 1).round().astype(int)
            peak = np.clip((goal[start:end, foot, 2].max() - 0.0355) * 0.77, 0.080, 0.125)
            for j, (a, b) in enumerate(pairwise(cuts)):
                moving = (foot + j) % 2
                side = 1 - 2 * moving
                lift = np.sin(np.pi * np.arange(b - a) / (b - a)) ** 2
                stance[a:b] = True
                stance[a + 1 : b, moving] = False
                target = goal[a:b]
                target[:, :, 2] = 0.0355
                target[:, moving, 2] += peak * lift
                target[:, :, 3:5] = 0
                target[:, :, :2] = (
                    ref[a:b, None, :2]
                    + 0.11 * left[a:b, None, :] * np.array([1, -1])[None, :, None]
                )
                ref[a:b, :2] -= 0.028 * side * lift[:, None] * left[a:b]
                target[:, :, 5] += np.angle(np.exp(1j * (yaw[a:b, None] - target[:, :, 5])))


def diff(n, width):
    return diags([-1.0, 1.0], [0, width], shape=((n - 1) * width, n * width), format="csr")


def priors(ref, goal, stance, fps, settings, spin):
    """Quadratic pose, timing and foot costs. Weights use metres and radians."""
    n, k = ref.shape
    scale = fps / 30
    d = diff(n, k) * scale
    a = diff(n - 1, k) @ d * scale
    position = [33, 33, 215, 30] + [5, 6, 4, 4, 4, 6] * 2
    velocity = [305, 305, settings.height_weight, 86] + [12, 16, 12, 10, 9, 10] * 2
    accel = [370, 370, 325, 41] + [39, 46, 38, 35, 32, 37] * 2
    track = (
        diags(np.tile(np.square(position), n))
        + d.T @ diags(np.tile(np.square(velocity), n - 1)) @ d
    )
    pose_cost = track + a.T @ diags(np.tile(np.square(accel), n - 2)) @ a

    target = goal.reshape(n, -1)
    weight = np.where(stance[:, :, None], [19.0, 19, 2100, 120, 86, 3], [22, 22, 325, 8, 8, 4])
    weight[:, :, 3:5] += (22 * (1 - ease((goal[:, :, 2] - 0.04) / 0.052)))[:, :, None]
    fixed = stance[1:] & stance[:-1]
    touching = stance[1:] | stance[:-1]
    low = np.maximum(goal[1:, :, 2], goal[:-1, :, 2]) - 0.0355
    grip = np.where(fixed, 2700, np.where(touching, 348, 163 * (1 - ease(low / 0.058))))
    slip = grip[:, :, None] * [1, 1, 0, 0, 0, 0.078] * scale
    # A loaded foot can pivot without translating. Locking yaw strains the ankle.
    slip[:, :, 5] *= 1.0 - 0.85 * spin[1:, None]
    step = diff(n, target.shape[1])
    accel = diff(n - 1, target.shape[1]) @ step * scale**2
    bend = diags(np.tile(np.square([110, 110, 65, 5, 5, 9]), 2 * (n - 2)))
    lock = diags(weight.ravel() ** 2)
    foot_cost = lock + accel.T @ bend @ accel + step.T @ diags(slip.ravel() ** 2) @ step
    return pose_cost, track @ ref.ravel(), foot_cost, lock @ target.ravel()


def set_legs(q, x):
    q[:, :3] = x[:, :3]
    q[:, 3] = np.cos(x[:, 3] / 2)
    q[:, 6] = np.sin(x[:, 3] / 2)
    q[:, 7:19] = x[:, 4:]


def ground(model, source, fps, settings=DEFAULT, music=None):
    """Fit the base and legs. Return edited poses and the shared support windows."""
    q = source.copy()
    spin = prepare_spin(q, fps, settings)
    com = np.empty((len(q), 2))
    feet, _ = kinematics(model, q, com=com)
    feet[:, :, 5] = np.unwrap(feet[:, :, 5], axis=0)
    stance = support(feet, fps)
    ref, goal, flight = tracks(q, feet, stance, fps, com, settings)
    enhance(q, ref, goal, stance, fps, music, settings.expression, flight)
    if not isinstance(settings, V5) and spin.any():
        replant(ref, goal, stance, spin, fps)
    # Unload the airborne foot as the supporting foot pivots.
    goal[:, :, 2] += np.maximum(goal[:, :, 2] - 0.035, 0) * settings.pivot_lift * spin[:, None]
    # A jump belongs to both feet. Do not multiply it by the swing or pivot gain.
    goal[:, :, 2] += flight[:, None]
    ref[:, 2] += 0.72 * spin * (0.735 - ref[:, 2])
    motion, target, contact, footprint = priors(ref, goal, stance, fps, settings, spin)
    n, k = ref.shape
    x = ref.copy()
    lo, hi = model.jnt_range[1:13].T
    lo = lo + 0.015
    lo[[3, 9]] = 0.12  # Leave knee extension for the next weight transfer.
    hi = hi - 0.015
    lo[[4, 10]] += 0.055
    lo[[5, 11]] += 0.035
    hi[[5, 11]] -= 0.035
    rate = abs(np.gradient(ref[:, 3])) * fps
    pivot = smooth(maximum_filter1d(ease((rate - 1.8) / 1.15), round(0.5 * fps)), 0.095 * fps)
    speeds = [1.04] * 3 + [3.8] + [settings.leg_speed] * 12
    # Keep space for the second leg even in the slower middle of a cross-step.
    pivot = np.maximum(pivot, spin * 0.91) + spin * settings.pivot_space / 0.083
    # Leave extra ankle range for the tracking controller during a pivot.
    lo = np.tile(lo, (n, 1))
    hi = np.tile(hi, (n, 1))
    lo[:, [4, 10]] += 0.104 * spin[:, None]
    lo[:, [5, 11]] += 0.060 * spin[:, None]
    hi[:, [5, 11]] -= 0.060 * spin[:, None]
    step_diff = diff(n, k)
    margin = model.geom_margin.copy()
    model.geom_margin[:] = 0.025
    try:
        for iteration in range(16):
            set_legs(q, x)
            h0, b0 = np.zeros((n, k, k)), np.zeros_like(x)
            feet, blocks = kinematics(model, q, constraints=(h0, b0))
            feet[:, :, 5] = np.unwrap(feet[:, :, 5], axis=0)
            foot_width(feet, blocks, ref[:, 3], goal[:, :, 2].max(1), h0, b0, pivot)
            jac = bsr_matrix((blocks.reshape(n, 12, k), np.arange(n), np.arange(n + 1))).tocsr()
            h = motion + jac.T @ contact @ jac
            rhs = target - motion @ x.ravel() + jac.T @ (footprint - contact @ feet.ravel())
            joints = x[:, 4:]
            excess = joints - np.clip(joints, lo, hi)
            w = np.zeros_like(x)
            w[:, 4:] = (excess != 0) * 280**2
            h += diags(w.ravel())
            rhs.reshape(n, k)[:, 4:] -= w[:, 4:] * excess
            h += bsr_matrix((h0, np.arange(n), np.arange(n + 1)))
            rhs += b0.ravel()
            # A smooth speed penalty lets a short accent exceed the target when necessary.
            change = np.diff(x, axis=0)
            gap = (np.abs(change) - np.array(speeds) / fps) * fps / 0.35
            weight = np.array([700] * 3 + [75] + [90] * 12)
            gradient = weight * expit(gap)
            error = np.logaddexp(0, gap) * weight * np.sign(change) * 0.35 / fps
            h += step_diff.T @ diags(gradient.ravel() ** 2) @ step_diff
            rhs -= step_diff.T @ (gradient * error).ravel()
            step = spsolve(h.tocsc(), rhs, permc_spec="NATURAL").reshape(n, k)
            x += np.clip(step, -0.28, 0.28) * (0.7 if iteration < 7 else 0.45)
            x[:, 4:] = np.clip(x[:, 4:], lo - 0.012, hi + 0.012)
    finally:
        model.geom_margin[:] = margin
    set_legs(q, x)
    separate(model, q, fps, buffer=True)
    return q, stance
