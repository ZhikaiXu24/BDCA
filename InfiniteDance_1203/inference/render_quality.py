"""Render and inspect the released 22-joint world-space representation."""
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema
from scipy.spatial.distance import cdist


JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def analyze(joints, codes, music, windows, fps):
    velocity = np.linalg.norm(np.diff(joints, axis=0), axis=2).mean(axis=1)
    if not len(velocity):
        return {"note": "At least two frames are needed for motion diagnostics"}
    motion_beats = argrelextrema(gaussian_filter1d(velocity, 5), np.less)[0]
    music_beats = np.flatnonzero(music[:len(velocity), 53].astype(bool))
    signed = np.empty(0)
    beat_score = None
    segments = []
    if len(motion_beats) and len(music_beats):
        offsets = motion_beats[None, :] - music_beats[:, None]
        signed = offsets[np.arange(len(music_beats)), np.abs(offsets).argmin(axis=1)]
        beat_score = float(np.exp(-(signed ** 2) / 18.0).mean())
        for start in range(0, len(joints), 30 * fps):
            use = (music_beats >= start) & (music_beats < start + 30 * fps)
            if use.any():
                values = signed[use]
                segments.append(dict(start_s=start / fps, beats=int(use.sum()),
                                     score=float(np.exp(-(values ** 2) / 18.0).mean()),
                                     median_signed_ms=float(np.median(values) * 1000 / fps),
                                     median_abs_ms=float(np.median(np.abs(values)) * 1000 / fps)))

    speed = velocity * fps
    still = speed < 0.10
    transitions = np.flatnonzero(np.diff(np.r_[False, still, False]))
    still_intervals = (transitions[1::2] - transitions[::2]) / fps
    seams = [win["retained_start_frame"] for win in windows[1:]]
    bones = np.linalg.norm(joints[:, 1:] - joints[:, PARENTS[1:]], axis=2)
    typical_bones = np.maximum(np.median(bones, axis=0), 1e-4)

    relative = joints - joints[:, [0]]
    starts = np.arange(0, max(0, len(joints) - fps + 1), fps // 2)
    repeat_pct = None
    if len(starts):
        clips = relative[starts[:, None] + np.arange(0, fps, 3)].reshape(len(starts), -1)
        distances = cdist(clips, clips, "euclidean") / np.sqrt(clips.shape[1])
        earlier = starts[:, None] - starts[None, :] >= 4 * fps
        valid = earlier.any(axis=1)
        if valid.any():
            nearest = np.where(earlier, distances, np.inf).min(axis=1)
            repeat_pct = float((nearest[valid] < 0.055).mean() * 100)

    counts = np.bincount(codes[:, 0], minlength=512)
    probs = counts[counts > 0] / len(codes)
    return dict(
        beat_alignment=beat_score, music_beats=len(music_beats), motion_beats=len(motion_beats),
        beat_by_30s=segments,
        median_abs_beat_error_ms=float(np.median(np.abs(signed)) * 1000 / fps) if len(signed) else None,
        median_joint_speed_mps=float(np.median(speed)), p95_joint_speed_mps=float(np.quantile(speed, .95)),
        max_static_s=float(still_intervals.max(initial=0)),
        long_static_s=float(still_intervals[still_intervals >= 0.5].sum()),
        near_repeat_pct=repeat_pct, token0_unique=int(len(probs)),
        token0_perplexity=float(np.exp(-sum(probs * np.log(probs)))),
        p95_relative_bone_length_deviation=float(np.quantile(np.abs(bones / typical_bones - 1), .95)),
        seams=[dict(t_s=frame / fps, speed_mps=float(speed[frame - 1]),
                    exceeds_clip_p95=bool(speed[frame - 1] > np.quantile(speed, .95))) for frame in seams],
        root_path_m=float(np.linalg.norm(np.diff(joints[:, 0, [0, 2]], axis=0), axis=1).sum()),
    )


def render(joints, audio, output, fps, title):
    cv2.setNumThreads(1)
    width, height = 800, 704
    bg = (31, 24, 20)
    copy = joints.astype(np.float32, copy=True)
    floor = float(np.quantile(copy[:, [7, 8, 10, 11], 1], .05))
    copy[:, :, 1] -= floor
    roots = copy[:, 0, :]
    centers = gaussian_filter1d(roots[:, [0, 2]], sigma=fps * .65, axis=0, mode="nearest")
    angle = np.deg2rad(32)
    sin_yaw, cos_yaw = np.sin(angle), np.cos(angle)
    scale = 225 / max(0.90, float(np.quantile(np.ptp(copy[:, :, 1], axis=1), .95)))
    scale *= 1.5
    sides = [(243, 225, 201) if "_" not in name else
             ((231, 180, 102) if name.startswith("left") else (132, 189, 246)) for name in JOINT_NAMES]

    def project(points, center):
        x, h, z = np.asarray(points).T
        x, z = x - center[0], z - center[1]
        across = cos_yaw * x + sin_yaw * z
        depth = -sin_yaw * x + cos_yaw * z
        image_x = width / 2 + scale * across
        image_y = 520 - scale * (0.95 * h + 0.28 * depth)
        return np.rint(np.column_stack([image_x, image_y])).astype(np.int32), depth

    def clock(seconds):
        minutes, seconds = divmod(seconds, 60)
        return f"{int(minutes):02d}:{seconds:04.1f}"

    output = Path(output)
    temporary = output.with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
        "-threads", "4", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(temporary),
    ]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            try:
                for i, (pose, center) in enumerate(zip(copy, centers)):
                    img = np.empty((height, width, 3), dtype=np.uint8)
                    img[:] = bg
                    grid_center = np.floor(center)
                    for offset in range(-5, 6):
                        x, z = grid_center
                        lines = [[x + offset, 0, z - 5], [x + offset, 0, z + 5],
                                 [x - 5, 0, z + offset], [x + 5, 0, z + offset]]
                        p, _ = project(lines, center)
                        grid = (63, 49, 41) if offset % 2 else (75, 59, 49)
                        cv2.line(img, tuple(p[0]), tuple(p[1]), grid, 1, cv2.LINE_AA)
                        cv2.line(img, tuple(p[2]), tuple(p[3]), grid, 1, cv2.LINE_AA)
                    trail = roots[max(0, i - 2 * fps):i + 1:2].copy()
                    trail[:, 1] = 0
                    track, _ = project(trail, center)
                    cv2.polylines(img, [track], False, (108, 123, 105), 2, cv2.LINE_AA)
                    p, depth = project(pose, center)
                    bones = sorted(range(1, len(pose)), key=lambda j: -(depth[j] + depth[PARENTS[j]]))
                    for j in bones:
                        a, b = tuple(p[PARENTS[j]]), tuple(p[j])
                        cv2.line(img, a, b, (19, 15, 13), 11, cv2.LINE_AA)
                        cv2.line(img, a, b, sides[j], 5, cv2.LINE_AA)
                    for j in np.argsort(-depth):
                        cv2.circle(img, tuple(p[j]), 9 if j == 15 else 5, sides[j], -1, cv2.LINE_AA)
                    cv2.rectangle(img, (0, 0), (width, 64), bg, -1)
                    cv2.putText(img, title.replace("_", " "), (31, 42),
                                cv2.FONT_HERSHEY_SIMPLEX, .72, (243, 225, 201), 1, cv2.LINE_AA)
                    cv2.rectangle(img, (0, height - 61), (width, height), bg, -1)
                    cv2.putText(img, f"{clock(i / fps)} / {clock(len(copy) / fps)}",
                                (31, height - 23), cv2.FONT_HERSHEY_SIMPLEX, .56,
                                (190, 180, 169), 1, cv2.LINE_AA)
                    cv2.line(img, (259, height - 29), (width - 31, height - 29), (81, 67, 56), 2, cv2.LINE_AA)
                    end = 259 + round((width - 290) * (i + 1) / len(copy))
                    cv2.line(img, (259, height - 29), (end, height - 29), (231, 180, 102), 2, cv2.LINE_AA)
                    process.stdin.write(img.tobytes())
            finally:
                process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg motion rendering failed")
        probe = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(temporary)], text=True))
        video, sound = (next(s for s in probe["streams"] if s["codec_type"] == kind)
                        for kind in ("video", "audio"))
        video_s, audio_s = float(video["duration"]), float(sound["duration"])
        if int(video["nb_frames"]) != len(joints) or video["avg_frame_rate"] != f"{fps}/1":
            raise RuntimeError("Rendered video frame count or frame rate disagrees with the action")
        if max(abs(float(video["start_time"])), abs(float(sound["start_time"])),
               abs(video_s - audio_s)) > 1 / fps + 0.002:
            raise RuntimeError("Rendered audio and video tracks differ by more than a frame")
        temporary.replace(output)
        return dict(video_s=video_s, audio_s=audio_s, video_frames=int(video["nb_frames"]),
                    video_codec=video["codec_name"], audio_codec=sound["codec_name"])
    finally:
        temporary.unlink(missing_ok=True)

