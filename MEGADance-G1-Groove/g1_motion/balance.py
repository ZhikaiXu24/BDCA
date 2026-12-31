"""One feed-forward correction of sustained travel error, in the dancer's frame."""

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation

from g1_motion.clearance import guide_arms, separate
from g1_motion.groove import DEFAULT, V5
from g1_motion.ground import kinematics
from g1_motion.robot import ease, smooth


def inclination(ref, actual, fps, source, source_fps, settings=DEFAULT):
    """Long windows avoid steering after each intentional step or push-off."""
    err = ref[:, :2] - actual[:, :2]
    t = np.arange(len(err)) / fps
    motion = smooth(err, 0.42 * fps)
    radius = round(3 * fps)
    idx = np.arange(len(err))
    left = np.maximum(0, idx - radius)
    right = np.minimum(len(err) - 1, idx + radius)
    velocity = (motion[right] - motion[left]) / (t[right] - t[left])[:, None]
    velocity = smooth(velocity, 0.92 * fps)
    bias = 0.80 * (0.72 * velocity + 0.28 * (err[-1] - err[0]) / t[-1])

    # Rotate the world offset into the aligned reference frame, not the robot's
    # measured yaw. Do not feed back a different dance phase after a turn.
    a = Rotation.from_quat(ref[:, 3:7], scalar_first=True).as_euler("ZYX")[:, 0]
    c, s = np.cos(a), np.sin(a)
    dx, dy = bias.T
    local = np.column_stack((c * dx + s * dy, c * dy - s * dx))
    angles = 0.127 * np.tanh(local * settings.drift_gain / 0.127)
    sample = np.arange(len(source)) / source_fps
    fit = PchipInterpolator(t, angles)(np.minimum(sample, t[-1]))
    heading = np.unwrap(2 * np.arctan2(source[:, 6], source[:, 3]))
    rate = maximum_filter1d(abs(np.gradient(heading)) * source_fps, round(0.43 * source_fps))
    turning = smooth(np.clip((rate - 1.9) / 0.96, 0.0, 1.0), 0.09 * source_fps)
    return fit * (1.0 - 0.75 * turning[:, None])


def undertracked(target, observed, hz, floor, settings=DEFAULT):
    """Measure local lost amplitude on the original clock, discounting reversed motion."""
    if isinstance(settings, V5):
        error = target - observed
        return np.sign(target) * np.clip(np.sign(target) * error, 0, abs(target))

    width = 0.18 * hz
    planned = smooth(target**2, width)
    actual = smooth(observed**2, width)
    similarity = smooth(target * observed, width) / np.sqrt(
        (planned + floor**2) * (actual + floor**2)
    )
    gain = 1 - np.sqrt(actual / (planned + 1e-10))
    missing = np.where(actual < planned, np.minimum(gain, 0.82), 0)
    return target * missing * ease((similarity + 0.26) / 0.68)


def rebound(ref, actual, fps, source, rate, settings=DEFAULT):
    """Restore only the vertical accents the pilot failed to follow at the same time."""

    def wave(y):
        return smooth(y, 0.053 * fps) - smooth(y, 0.32 * fps)

    target = wave(ref[:, 2])
    missing = undertracked(target, wave(actual[:, 2]), fps, 0.0025, settings)
    gain = 1.38 if isinstance(settings, V5) else 1.55
    # Leave more headroom to flex than to extend. Never request a new accent.
    delta = np.clip(gain * missing, -0.029, 0.012)
    delta = smooth(delta, 0.038 * fps)
    t = np.arange(len(source)) / rate
    z = np.interp(t, np.arange(len(ref)) / fps, delta)
    yaw = np.unwrap(2 * np.arctan2(source[:, 6], source[:, 3]))
    fast = maximum_filter1d(abs(np.gradient(yaw)) * rate, round(0.55 * rate))
    leg_speed = abs(np.gradient(source[:, 7:19], axis=0)).max(1) * rate
    intensity = maximum_filter1d(leg_speed, round(0.27 * rate))
    active = (
        ease((source[:, 2] - 0.635) / 0.055)
        * (1 - ease((fast - 1.55) / 1.03))
        * (1 - ease((intensity - 4.25) / 2.20))
    )
    extension = 0.0005 + np.minimum(source[:, 10], source[:, 16]) ** 2 * 0.05
    return smooth(np.minimum(z, extension) * active, 0.04 * rate)


def refit(model, source, angles, fps, pulse=0.0):
    """Tip the root about the floor and solve simultaneously for both ankle poses."""
    q = source.copy()
    base = Rotation.from_quat(source[:, 3:7], scalar_first=True)
    tilt = Rotation.from_euler("YX", np.column_stack((angles[:, 0], -angles[:, 1])))
    radius = np.zeros_like(source[:, :3])
    radius[:, 2] = source[:, 2] - 0.035
    q[:, :3] += base.apply(tilt.apply(radius) - radius)
    q[:, 3:7] = (base * tilt).as_quat(scalar_first=True)
    goal = kinematics(model, source)[0]
    # At full extension the ankle Jacobian cannot distinguish the two knee branches.
    for hip in (7, 13):
        bend = np.maximum(0.16 - q[:, hip + 3], 0)
        q[:, hip : hip + 6] += bend[:, None] * [-0.5, 0, 0, 1, -0.5, 0]
    lower, upper = model.jnt_range[1:13].T
    lower, upper = lower + 0.002, upper - 0.002
    lower[[3, 9]] = 0.10
    weight = np.array([1.0, 1.0, 2.8, 0.36, 0.36, 0.24])
    # Twelve ankle constraints, thirteen variables (root height and twelve leg joints).
    for _ in range(6):
        pose, blocks = kinematics(model, q)
        gap = goal - pose
        gap[:, :, 3:] = np.angle(np.exp(1j * gap[:, :, 3:]))
        j = blocks[:, :, :, [2, *range(4, 16)]]
        a = (j * weight[None, None, :, None]).reshape(len(q), 12, 13)
        b = (gap * weight).reshape(len(q), 12, 1)
        at = a.transpose(0, 2, 1)
        gram = at @ a
        loss = at @ b
        gram[:, 0, 0] += 0.18
        loss[:, 0, 0] += 0.18 * (source[:, 2] + pulse - q[:, 2])
        # Re-solve for knees near extension. Clipping a knee
        # alone leaves all the position error in the planted foot.
        system = gram + 0.00015 * np.eye(13)
        delta = np.linalg.solve(system, loss)[..., 0]
        next_pose = q[:, 7:19] + delta[:, 1:]
        excess = next_pose - np.clip(next_pose, lower, upper)
        rows, cols = np.nonzero(excess * np.isin(np.arange(12), [3, 9]))
        if len(rows):
            system[rows, cols + 1, cols + 1] += 20.0
            loss[rows, cols + 1, 0] += 20.0 * (delta[rows, cols + 1] - excess[rows, cols])
            delta = np.linalg.solve(system, loss)[..., 0]
        delta *= np.minimum(1.0, 0.25 / np.maximum(0.001, abs(delta).max(1, keepdims=True)))
        q[:, 2] += delta[:, 0]
        q[:, 7:19] = np.clip(q[:, 7:19] + delta[:, 1:], lower, upper)
    separate(model, q, fps)
    return q


def pass_hips(model, q, fps, actual, rate, settings=DEFAULT):
    """Give a swinging wrist extra clearance only where the pilot passes a hip closely."""
    data = mujoco.MjData(model)
    ids = [
        model.body(side + "_" + joint + "_link").id
        for side in ("left", "right")
        for joint in ("wrist_yaw", "hip_roll")
    ]
    distance = np.empty((len(actual), 2))
    for i, pose in enumerate(actual):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        v = data.xpos[ids[::2]] - data.xpos[ids[1::2]]
        distance[i] = np.linalg.norm(v, axis=1)
    gain = np.clip((settings.hip_distance - distance) / 0.036, 0, 1)
    gain = smooth(maximum_filter1d(gain, round(0.14 * rate), axis=0), 0.072 * rate)
    t = np.arange(len(q)) / fps
    u = np.arange(len(actual)) / rate
    q[:, 23] += 0.075 * np.interp(t, u, gain[:, 0])
    q[:, 30] -= 0.075 * np.interp(t, u, gain[:, 1])


def torso(q):
    """Torso rotation in the pelvis heading frame, including actual pelvis lean."""
    base = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    heading = base.as_euler("ZYX")[:, 0]
    waist = Rotation.from_euler("ZXY", q[:, 19:22])
    return (Rotation.from_euler("z", -heading) * base * waist).as_euler("ZXY")


def recover_waist(model, q, fps, ref, actual, hz, settings=DEFAULT):
    """Reinstate undertracked chest accents, leaving hands and fast turns alone."""

    def wave(x):
        return smooth(x, 0.058 * hz) - smooth(x, 0.38 * hz)

    yaw = Rotation.from_quat(ref[:, 3:7], scalar_first=True).as_euler("ZYX")[:, 0]
    speed = maximum_filter1d(abs(np.gradient(np.unwrap(yaw))) * hz, round(0.48 * hz))
    active = smooth(1.0 - ease((speed - 1.45) / 1.05), 0.13 * hz)
    desired = wave(torso(ref))
    missing = undertracked(desired, wave(torso(actual)), hz, 0.012, settings)
    gain = 1.24 if isinstance(settings, V5) else 1.47
    change = smooth(np.clip(gain * missing, -0.082, 0.082) * active[:, None], 0.053 * hz)
    t = np.arange(len(q)) / fps
    u = np.arange(len(ref)) / hz
    correction = np.column_stack([np.interp(t, u, a) for a in change.T])
    value = q[:, [19, 20, 21]]
    fast = maximum_filter1d(abs(np.gradient(value, axis=0)) * fps, round(0.13 * fps), axis=0)
    amount = smooth(1 - ease((fast - 5.0) / 2.8), 0.045 * fps)
    lo, hi = model.jnt_range[13:16].T
    q[:, 19:22] = np.clip(value + correction * amount, lo, hi)
    separate(model, q, fps)


def compensate(model, source, fps, execution, settings=DEFAULT):
    """Consume only the nominal pilot run. Never edit the execution being evaluated."""
    start = int(execution["prefix"])
    end = start + int(execution["n"])
    ref, actual = execution["ref"][start:end], execution["q"][start:end]
    rate = int(execution["fps"])
    angles = inclination(ref, actual, rate, source, fps, settings)
    pulse = rebound(ref, actual, rate, source, fps, settings)
    q = refit(model, source, angles, fps, pulse)
    pass_hips(model, q, fps, actual, rate, settings)
    guide_arms(model, q, fps, actual, rate, settings.palm_clearance)
    recover_waist(model, q, fps, ref, actual, rate, settings)
    return q
