"""Render a single G1 reference preview."""

import subprocess

import mujoco
from scipy.ndimage import gaussian_filter1d


def render_preview(model, frames, fps, audio, output):
    width = height = 640
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    tracks = gaussian_filter1d(frames[:, :2], 0.40 * fps, axis=0, mode="nearest")
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth = 145
    camera.elevation = -13
    camera.distance = 2.45
    # An existing preview already contains the original AAC and any attribution.
    codec = ["-c:a", "copy"] if audio.suffix.lower() == ".mp4" else ["-c:a", "aac", "-b:a", "192k"]
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-t",
        str(len(frames) / fps),
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "1",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        *codec,
        "-movflags",
        "+faststart",
        str(output),
    ]
    with (
        mujoco.Renderer(model, height=height, width=width) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as encoder,
    ):
        for pose, center in zip(frames, tracks):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (*center, 0.66)
            renderer.update_scene(data, camera=camera)
            encoder.stdin.write(renderer.render().tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg preview encoding failed")
