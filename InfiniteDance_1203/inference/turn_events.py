"""Selective large-turn editing in Y-up joint space, without time warping."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from inference.motion_geometry import ANKLES, HIPS, KNEES, TOES, XZ, unit


TURN_THRESHOLD_DEG = 120
RETAINED_TURN_DEG = 30


def rotate_plane(vectors, angles):
    x, z = vectors[..., 0], vectors[..., 1]
    c, s = np.cos(angles), np.sin(angles)
    return np.stack((c * x - s * z, s * x + c * z), axis=-1)


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def fit_legs(pose, ankles):
    """Shift the pelvis into reach and solve each leg analytically."""
    root = pose[:, 0].copy()
    hip_offset = pose[:, HIPS] - root[:, None]
    thighs = np.median(np.linalg.norm(pose[:, KNEES] - pose[:, HIPS], axis=-1), axis=0)
    shins = np.median(np.linalg.norm(pose[:, ANKLES] - pose[:, KNEES], axis=-1), axis=0)
    reach = thighs + shins - .02
    for _ in range(8):
        for side in range(2):
            offset = root + hip_offset[:, side] - ankles[:, side]
            excess = np.maximum(np.linalg.norm(offset, axis=-1) - reach[side], 0)
            root -= unit(offset) * excess[:, None]

    result = pose + (root - pose[:, 0])[:, None]
    for side, (hip, knee, ankle) in enumerate(zip(HIPS, KNEES, ANKLES)):
        origin = result[:, hip]
        offset = ankles[:, side] - origin
        direction = unit(offset)
        distance = np.linalg.norm(offset, axis=-1).clip(min=1e-6)
        along = (thighs[side] ** 2 - shins[side] ** 2 + distance ** 2) / (2 * distance)
        bend = unit(pose[:, knee] - pose[:, hip])
        bend -= np.sum(bend * direction, axis=-1, keepdims=True) * direction
        height = np.sqrt(np.maximum(thighs[side] ** 2 - along ** 2, 0))
        result[:, knee] = origin + direction * along[:, None] + unit(bend) * height[:, None]
        result[:, ankle] = ankles[:, side]
    return result


def heading(joints):
    hips = joints[:, HIPS[0]] - joints[:, HIPS[1]]
    return np.unwrap(np.arctan2(hips[:, 2], hips[:, 0]))


def contacts_from_motion(joints, features, fps):
    floor = np.quantile(joints[:, TOES, 1], .08)
    speed = np.linalg.norm(np.gradient(joints[:, TOES], axis=0), axis=-1) * fps
    confidence = features[:, -4:].reshape(-1, 2, 2).mean(-1)
    return median_filter((joints[:, TOES, 1] - floor < .065) &
                         (speed < np.where(confidence > .7, .38, .22)), size=(5, 1))


def detect_turns(yaw, fps, threshold_deg=TURN_THRESHOLD_DEG, reversal_deg=25):
    """Directional excursions: small reversals do not split a slow full turn."""
    smooth = gaussian_filter1d(yaw, .12 * fps, mode="nearest")
    reversal = np.radians(reversal_deg)
    pivots = [0]
    direction, peak = 0, 0
    for i in range(1, len(smooth)):
        if direction == 0:
            delta = smooth[i] - smooth[peak]
            if abs(delta) >= reversal:
                direction = 1 if delta > 0 else -1
                peak = i
        elif direction * (smooth[i] - smooth[peak]) >= 0:
            peak = i
        elif direction * (smooth[peak] - smooth[i]) >= reversal:
            pivots.append(peak)
            direction = -direction
            peak = i
    pivots.append(len(smooth) - 1)
    events = []
    for start, end in zip(pivots, pivots[1:]):
        angle = smooth[end] - smooth[start]
        if abs(angle) >= np.radians(threshold_deg):
            events.append(dict(start=int(start), end=int(end), angle_deg=float(np.degrees(angle))))
    return smooth, events


def edit_turns(joints, features, fps, threshold_deg=TURN_THRESHOLD_DEG,
               retained_deg=RETAINED_TURN_DEG):
    """Compress only large heading excursions; preserve limb motion and timing.

    The correction follows the observed turn progression, not clock time.
    Non-event frames undergo only a constant rigid heading transform.
    """
    source = joints.astype(np.float64)
    yaw = heading(source)
    smooth, events = detect_turns(yaw, fps, threshold_deg)
    correction = np.zeros(len(source))
    active = np.zeros(len(source), bool)
    for event in events:
        a, b = event["start"], event["end"]
        delta = smooth[b] - smooth[a]
        removed = delta - np.sign(delta) * np.radians(retained_deg)
        ramp = (smooth[a:b + 1] - smooth[a]) / delta
        correction[a:b + 1] += removed * ramp
        correction[b + 1:] += removed
        active[a:b + 1] = True
    contacts = contacts_from_motion(source, features, fps)
    root = source[:, 0].copy()
    steps = np.diff(root[:, XZ], axis=0, prepend=root[:1, XZ])
    root[:, XZ] = root[0, XZ] + np.cumsum(rotate_plane(steps, -correction), axis=0)
    relative = source - source[:, :1]
    relative[..., XZ] = rotate_plane(relative[..., XZ], -correction[:, None])
    pose = relative + root[:, None]

    # Correct stance drift only where a stance overlaps an edited event.
    # Taper beyond the stance so the swing does not acquire a position jump.
    ankles = pose[:, ANKLES].copy()
    repair = np.zeros(len(source), bool)
    fade = max(3, round(.15 * fps))
    for side in range(2):
        for a, b in spans(contacts[:, side]):
            if b - a < 3 or not active[a:b].any():
                continue
            anchor = pose[a:b, ANKLES[side]].mean(0)
            offset = anchor - pose[a:b, ANKLES[side]]
            ankles[a:b, side] += offset
            repair[a:b] = True
            for indices, shift in ((np.arange(max(0, a - fade), a), offset[0]),
                                   (np.arange(b, min(len(source), b + fade)), offset[-1])):
                if not len(indices):
                    continue
                distance = a - indices if indices[0] < a else indices - b + 1
                weight = .5 + .5 * np.cos(np.pi * distance / (fade + 1))
                ankles[indices, side] += weight[:, None] * shift
                repair[indices] = True
    result = pose.copy()
    if repair.any():
        # Stance anchors must not create a new crossed step. Preserve original
        # crossing choreography, but keep originally open feet on their sides.
        lateral = pose[:, HIPS[0]] - pose[:, HIPS[1]]
        lateral[:, 1] = 0
        lateral /= np.linalg.norm(lateral, axis=1, keepdims=True)
        original_width = np.sum((pose[:, ANKLES[0]] - pose[:, ANKLES[1]]) * lateral, axis=1)
        repaired_width = np.sum((ankles[:, 0] - ankles[:, 1]) * lateral, axis=1)
        gap = np.where(repair & (original_width > 0), np.maximum(np.minimum(.04, original_width) - repaired_width, 0), 0)
        ankles[:, 0] += .5 * gap[:, None] * lateral
        ankles[:, 1] -= .5 * gap[:, None] * lateral
        # Keep the original bend plane rather than force both knees forward.
        fitted = fit_legs(pose[repair], ankles[repair])
        fitted[:, TOES] = ankles[repair] + (pose[repair][:, TOES] - pose[repair][:, ANKLES])
        result[repair] = fitted
    report = dict(threshold_deg=threshold_deg, retained_deg=retained_deg, events=events,
                  edited_heading_frames=int(active.sum()), contact_repair_frames=int(repair.sum()),
                  max_correction_deg=float(np.max(np.abs(np.degrees(correction)))))
    return result.astype(np.float32), contacts, report
