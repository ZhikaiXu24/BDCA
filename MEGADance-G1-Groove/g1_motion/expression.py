"""Edit accents on the source clock, before fitting the G1 support feet."""

import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import find_peaks, resample_poly, spectrogram

from g1_motion.robot import ease, smooth

LEVELS = {"off": 0.0, "natural": 1.0, "bold": 1.17}


def music_accents(path, frames, fps):
    """Low and broad-band attacks in the actual recording. No metronome or time warp."""
    if path is None:
        return None
    if Path(path).suffix.lower() == ".wav":
        sr, pcm = wavfile.read(path)
        x = pcm.astype(np.float32)
        if x.ndim == 2:
            x = x.mean(1)
        x = resample_poly(x, 12000, sr)
    else:
        # Original G1 folders often supply the soundtrack only inside preview.mp4.
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            "12000",
            "-f",
            "f32le",
            "-",
        ]
        x = np.frombuffer(subprocess.check_output(command), dtype="<f4")
    x = x[: round(frames / fps * 12000)]
    if len(x) < 720:
        return None
    f, t, magnitude = spectrogram(
        x, 12000, window="hann", nperseg=600, noverlap=480, mode="magnitude"
    )
    log = np.log1p(magnitude * 80 / max(1e-7, magnitude.max()))
    flux = np.maximum(np.diff(log, axis=1), 0)
    novelty = np.zeros(flux.shape[1])
    for band in (f < 180, (f >= 180) & (f < 5000)):
        rise = flux[band].mean(0)
        novelty += 0.5 * rise / max(np.percentile(rise, 97), 1e-6)
    out = np.interp(np.arange(frames) / fps, t[1:] + 0.01, smooth(novelty, 1.4), left=0, right=0)
    return np.clip(out / max(np.percentile(out, 96), 1e-5), 0, 1.5)


def stroke(x, fps):
    """A signed excursion around the local pose. Both filters are centered."""
    return smooth(x, 0.052 * fps) - smooth(x, 0.43 * fps)


def energy(a, fps):
    return np.sqrt(smooth(np.mean(a * a, axis=1), 0.57 * fps))


def headroom(q, fps):
    """Keep turns, long holds, lead-in and release intact. Fast legs can have quiet arms."""
    yaw = np.unwrap(2 * np.arctan2(q[:, 6], q[:, 3]))
    turn = maximum_filter1d(abs(np.gradient(yaw)) * fps, round(0.76 * fps))
    speed = abs(np.gradient(q[:, 7:19], axis=0)).max(1) * fps
    moving = np.linalg.norm(np.gradient(smooth(q[:, 7:], 1.0), axis=0), axis=1) * fps
    free = (1 - ease((turn - 1.15) / 1.05)) * ease(maximum_filter1d(moving, 9) / 1.45)
    legs = free * (1 - ease((maximum_filter1d(speed, round(0.36 * fps)) - 4) / 2))
    t = np.arange(len(q))
    fade = ease(np.minimum(t, t[::-1]) / (fps * 0.60))
    return smooth(free, 0.13 * fps) * fade, smooth(legs, 0.13 * fps) * fade


def reach(q, active, fps, bold):
    """Let an underused arm answer the opposite knee. Preserve fast reveals and claps."""
    knee = stroke(q[:, [10, 16]], fps)
    arms = stroke(q[:, [22, 23, 24, 25, 29, 30, 31, 32]], fps)
    activity = energy(arms, fps)
    quiet = 1 - ease((activity - 0.11) / 0.11)
    lead = np.tanh(2.2 * (knee[:, 0] - knee[:, 1]))
    down = np.tanh(2.0 * knee.mean(1))
    for i, j, limit, gain, full in (
        (19, 22, 0.10, 0.51, 0.115),
        (22, 26, 0.32, 0.86, 0.24),
        (29, 33, 0.32, 0.86, 0.24),
    ):
        part = q[:, i:j]
        accent = stroke(part, fps)
        shy = 1 - ease((energy(accent, fps) - 0.45 * full) / full)
        speed = maximum_filter1d(abs(np.gradient(part, axis=0)).max(1) * fps, round(0.3 * fps))
        gate = smooth(1 - ease((speed - 4.2) / 2.65), 0.10 * fps)
        extra = limit * np.tanh(gain * accent / limit) * (0.12 + 0.88 * shy[:, None])
        if i > 19:
            sign = 1 if i == 22 else -1
            # Favor opening over driving the hands deeper into the body.
            extra[:, 1] += sign * 0.86 * np.maximum(0, -sign * extra[:, 1])
            extra *= 0.60 + 0.4 * ease((sign * part[:, 1] - 0.12) / 0.45)[:, None]
            drive = -sign * lead
            opening = np.maximum(0, drive + 0.5 * down)
            swing = np.c_[
                -0.43 * drive - 0.16 * down,
                sign * (0.30 * opening + 0.15 * abs(lead)),
                sign * 0.20 * opening,
                0.17 * drive,
            ]
            extra += quiet[:, None] * smooth(swing, 1.7)
            if bold:
                # Widen an existing sweep. Leave room for the hands to come
                # together when the upper arm rotates inward.
                arc = ease((sign * part[:, 1] - 0.02) / 0.32)
                arc *= np.tanh(3.5 * np.linalg.norm(accent, axis=1))
                extra[:, 1] += sign * 0.165 * arc
                arc *= ease((sign * part[:, 2] + 0.52) / 0.52)
                extra[:, 0] -= 0.12 * arc
                extra[:, 3] += 0.32 * arc * ease((1.28 - part[:, 3]) / 0.62)
        part += extra * (active * gate)[:, None]


def gestures(q, fps, music):
    """Favor an existing change of direction close to a musical attack."""
    h = round(0.14 * fps)
    upper = smooth(q[:, [19, 20, 21, 22, 23, 25, 29, 30, 32]], 0.055 * fps)
    bend = np.zeros(len(q))
    bend[h:-h] = np.linalg.norm(2 * upper[h:-h] - upper[2 * h :] - upper[: -2 * h], axis=1)
    strength = ease(bend / 0.52)
    if music is not None:
        strength = (0.56 * strength + 0.44 * music) * ease(maximum_filter1d(bend, 9) / 0.19)
    return strength


def steps(q, ref, goal, stance, room, fps, music, gains):
    """Adjust support and ankle goals together. The existing solve handles both feet."""
    weak = 1 - ease((energy(stroke(q[:, [10, 16]], fps), fps) - 0.08) / 0.22)
    travel = [0.032, 0.054, 0.038] * np.tanh(stroke(ref[:, :3], fps) * [17, 22, 38])
    crest = maximum_filter1d(np.maximum(0, travel[:, 2]), round(fps * 0.5))
    travel[:, 2] -= smooth(crest, 0.14 * fps) * 0.64
    ref[:, :3] += travel * (room * (0.20 + 0.80 * weak))[:, None]

    forward = np.stack((np.cos(ref[:, 3]), np.sin(ref[:, 3])), axis=1)
    left = forward[:, ::-1] * [-1, 1]
    hits = gestures(q, fps, music)
    # Clarify low steps at the original takeoff and landing, leaving high kicks alone.
    for foot, sign in enumerate((1, -1)):
        height = goal[:, foot, 2] - 0.0355
        low = 1 - ease((maximum_filter1d(height, 15) - 0.072) / 0.10)
        pulse = ease(height / 0.051) * low * room * (0.08 + 0.92 * weak)
        pulse *= 0.7 + smooth(maximum_filter1d(hits, 12), 3) * 0.4
        ref[:, :2] -= 0.041 * sign * smooth(pulse, 4)[:, None] * left
        goal[:, foot, 2] += 0.105 * pulse
        goal[:, foot, :2] += (0.064 * forward + 0.017 * sign * left) * pulse[:, None]

    # Only open new swing windows inside prolonged double support.
    valid = minimum_filter1d(stance.all(1).astype(float), round(1.20 * fps))
    score = hits * valid * room * weak
    if music is not None:
        # An arm can mark a break in the music without asking for a footfall.
        score *= ease(maximum_filter1d(music, round(0.40 * fps)) / 0.35)
    score[: round(0.7 * fps)] = score[-round(0.7 * fps) :] = 0
    t = np.arange(len(q))
    # Compensate for typical tracking lag with a small lead on the new step only.
    prev, last = -2 * fps, 0
    for i in find_peaks(score, height=0.32, distance=1.04 * fps)[0]:
        foot = 1 - last if i - prev < 2 * fps else int(q[i, 22] < q[i, 29])
        sign = 1 - 2 * foot
        prev, last = i, foot
        width = (0.235 + 0.067 * hits[i]) * fps
        x = (t - i + 0.05 * fps) / width
        gain = gains[i]
        amount = room[i] * gain * (0.87 + 0.22 * hits[i])
        lift = np.cos(np.pi / 2 * np.clip(x, -1, 1)) ** 2 * amount
        pressure = np.exp(-0.5 * ((t - i + 0.11 * fps) / (0.22 * fps)) ** 2) * amount
        stance[abs(x) < 1, foot] = False
        side = 0.03 + 0.09 * ease(abs(q[i, 20]) / 0.19)
        # Avoid overreaching from a wide stance. Bring the knee back in front
        # of its hip and shift more weight to the standing leg.
        shift = (0.19 - 0.74 * side) * forward + side * sign * left
        distance = np.linalg.norm(goal[i, foot, :2] + shift[i] - ref[i, :2])
        tuck = ease((distance - 0.18) / 0.12)
        near = (
            ref[:, :2]
            - goal[:, foot, :2]
            + (0.18 - 0.45 * side) * forward
            + (0.09 + 0.4 * side) * sign * left
        )
        leverage = max(1.0, (1 + 0.16 * tuck) / gain)
        goal[:, foot, 2] += 0.182 * lift * leverage
        pressure *= leverage
        goal[:, foot, :2] += lift[:, None] * ((1 - tuck) * shift + tuck * near)
        ref[:, :2] -= 0.082 * sign * pressure[:, None] * left
        ref[:, 2] -= 0.013 * amount * np.exp(-0.5 * ((t - i - 0.13 * fps) / (0.13 * fps)) ** 2)


def enhance(q, ref, goal, stance, fps, music, level, flight=None):
    gain = LEVELS[level]
    if gain:
        upper, lower = headroom(q, fps)
        # During a high kick leave the supporting ankle room to balance the upper body.
        height = goal[:, :, 2].max(1) - 0.0355
        high = maximum_filter1d(ease((height - 0.115) / 0.120), round(0.64 * fps))
        kick = smooth(high, 0.13 * fps)
        upper *= 1 - 0.81 * kick
        lower *= 1 - 0.45 * kick
        if flight is not None and flight.any():
            jumping = maximum_filter1d(flight > 0.001, round(0.90 * fps))
            lower *= 1 - smooth(jumping.astype(float), 0.08 * fps)
        # Bold adds step height only during sustained two-foot support. Use the
        # original stance here, before steps() opens a swing window.
        stable = np.zeros(len(q))
        if level == "bold":
            held = minimum_filter1d(stance.all(1).astype(float), round(1.85 * fps))
            stable = smooth(held, 0.25 * fps)
        steps(q, ref, goal, stance, lower, fps, music, 1 + (gain - 1) * stable)
        reach(q, upper, fps, level == "bold")
