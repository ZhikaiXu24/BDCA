"""Render a G1 preview and a synchronized, original-left V4 comparison."""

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


def label(text, x, y, size, color):
    return (
        f"drawtext=font='DejaVu Sans':text='{text}':fontsize={size}:fontcolor={color}:x={x}:y={y}"
    )


def compare(original, edited, output):
    graph = [
        "[0:v][1:v]hstack=shortest=1,pad=1280:720:0:44:color=0x0B1826",
        "drawbox=x=639:y=44:w=2:h=640:color=0x0B1826:t=fill",
        "drawbox=x=0:y=41:w=640:h=3:color=0x83A0C1:t=fill",
        "drawbox=x=640:y=41:w=640:h=3:color=0x55E4C3:t=fill",
        label("ORIGINAL   /   G1", "320-text_w/2", 12, 20, "0xE3ECF7"),
        label("V4   /   GROUNDED", "960-text_w/2", 12, 20, "0x74F5D7"),
        label("MEGADance    /    Unitree G1", 24, 694, 17, "0xF3F6FC"),
        label(r"%{pts\:hms}", "w-text_w-24", 694, 17, "0xE3ECF7"),
    ]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-i",
            str(original),
            "-i",
            str(edited),
            "-filter_complex",
            ",".join(graph) + "[v]",
            "-map",
            "[v]",
            "-map",
            "0:a",
            "-map_metadata",
            "0",
            "-metadata",
            "title=G1 original vs V4",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-threads",
            "6",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(output),
        ],
        check=True,
    )
