"""Render a kinematic MuJoCo G1 playback and mux the source recording."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco
from scipy.ndimage import gaussian_filter1d


def render_preview(model, frames, fps, audio, output):
    width, height = 640, 640
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    tracks = gaussian_filter1d(frames[:, :2], .40 * fps, axis=0, mode="nearest")
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth = 145
    camera.elevation = -13
    camera.distance = 2.45
    with TemporaryDirectory(dir=output.parent) as folder:
        video = Path(folder) / "preview.mp4"
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0", "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-threads", "4",
            "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(video),
        ]
        with mujoco.Renderer(model, height=height, width=width) as renderer, \
                subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index, (pose, center) in enumerate(zip(frames, tracks)):
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                camera.lookat[:] = (*center, .66)
                renderer.update_scene(data, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())
                if (index + 1) % (30 * fps) == 0:
                    print(f"Rendered {(index + 1) / fps:.0f} s", flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg preview encoding failed")
        video.replace(output)

