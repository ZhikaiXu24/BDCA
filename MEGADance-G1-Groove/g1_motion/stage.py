"""Render paired 50 Hz reference or closed-loop states on the original music clock."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pack_view import build, check
from PIL import Image, ImageDraw, ImageFont
from render_stage import Actor, Studio

INK = "#102134"
TEAL = "#5BE3C0"
PALE = "#C6D7E6"
FPS = 50
WIDTH = 640
HEIGHT = 600


@lru_cache(maxsize=12)
def font(size, style=""):
    return ImageFont.truetype(f"DejaVuSans{style}.ttf", size)


def actor(folder, key, tree):
    with np.load(folder / "execution.npz") as z:
        start = int(z["prefix"])
        dance = slice(start, start + int(z["n"]))
        if int(z["fps"]) != FPS:
            raise ValueError("Expected 50 Hz GRIT states")
        check(z[key][dance], tree)
        return Actor(z[key][dance], tree, z["ref"][dance])


def map_view(draw, x, y, dancer, i, scale):
    """Fixed ground coordinates make drift visible despite the two following cameras."""
    draw.rounded_rectangle((x - 48, y - 48, x + 48, y + 48), radius=10, fill="#F1F6FA")
    draw.line((x - 40, y, x + 40, y), fill="#C2CEDA")
    draw.line((x, y - 40, x, y + 40), fill="#C2CEDA")
    for poses, color, rad in ((dancer.ref, "#80A0BB", 5), (dancer.q, INK, 3)):
        pts = [tuple(pt) for pt in [x, y] - poses[max(0, i - 50) : i + 1, :2] * scale]
        a, b = pts[-1]
        draw.line(pts, fill=color, width=2)
        draw.ellipse((a - rad, b - rad, a + rad, b + rad), fill=color)


def clock(seconds):
    return f"{int(seconds) // 60:02d}:{seconds % 60:05.2f}"


def review_label(report):
    if report["full_passed"]:
        return "12 / 12", "#276456"
    if not report["passed_screen"]:
        return "REVIEW", "#A0421A"
    return "PARTIAL", "#795B13"


def frame(studio, dancers, i, title, style, executed, preset, scale, labels):
    canvas = Image.new("RGB", (1280, 720), INK)
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 31), title, font=font(26, "-Bold"), anchor="lm", fill="white")
    draw.text((1254, 31), style.upper(), font=font(18, "-Bold"), anchor="rm", fill=TEAL)
    for j, dancer in enumerate(dancers):
        x = j * WIDTH
        pixels = studio.render(dancer, i, angle=16, height=1.78)
        canvas.paste(Image.fromarray(pixels), (x, 62))
        draw.rounded_rectangle(
            (x + 22, 82, x + 85, 116), radius=8, fill=INK if j == 0 else "#075B51"
        )
        draw.text(
            (x + 54, 99),
            "V5" if j == 0 else "V6",
            font=font(19, "-Bold"),
            fill="white",
            anchor="mm",
        )
        draw.text(
            (x + 99, 99),
            preset.upper() if j else "DEFAULT",
            font=font(17, "-Bold"),
            fill="#084A45" if j else INK,
            anchor="lm",
        )
        label, color = labels[j]
        draw.text((x + WIDTH - 23, 99), label, font=font(16, "-Bold"), fill=color, anchor="rm")
        if executed:
            map_view(draw, x + 70, 570, dancer, i, scale)
            draw.text(
                (x + 70, 636),
                f"{dancer.drift[i]:.2f} m",
                font=font(16, "-Bold"),
                fill=INK,
                anchor="mm",
            )
    draw.line((639, 62, 639, 661), fill="#8297A9", width=2)
    n = len(dancers[0].q)
    draw.rectangle((0, 662, 1279, 665), fill="#43586A")
    draw.rectangle((0, 662, round(1279 * (i + 1) / n), 665), fill=TEAL)
    label = "GRIT  /  MuJoCo" if executed else "REFERENCE"
    draw.text((25, 692), label, font=font(19, "-Bold"), fill=TEAL, anchor="lm")
    if executed:
        draw.text(
            (640, 692),
            "XY offset     •     target  /  tracked",
            font=font(16),
            fill=PALE,
            anchor="mm",
        )
    else:
        draw.text((640, 692), "G1    /    50 Hz", font=font(16), fill=PALE, anchor="mm")
    draw.text(
        (1254, 692),
        f"{clock(i / FPS)}    /    {clock(n / FPS)}",
        font=font(18, "Mono"),
        fill="white",
        anchor="rm",
    )
    return canvas


def render(folder, audio, key, title, style, tree, studio, comment=""):
    dancers = [actor(folder / version, key, tree) for version in ("v5", "v6")]
    n = len(dancers[0].q)
    if len(dancers[1].q) != n:
        raise ValueError("Both sides must use the same music interval")
    scale = 41 / max(1.0, *(abs(x[:, :2]).max() for d in dancers for x in (d.q, d.ref)))
    setting = json.loads((folder / "result.json").read_text())
    labels = [review_label(setting[v]) for v in ("v5", "v6")]
    preset = setting["effective"]["expression"]
    if setting["effective"]["turning"] == "limit":
        preset += " / limit"
    output = folder / ("execution.mp4" if key == "q" else "reference.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "1",
        "-metadata",
        f"title={title} / {style} / {output.stem}",
        "-af",
        "apad",
        "-t",
        str(n / FPS),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
    ]
    if comment:
        cmd.extend(["-metadata", f"comment={comment}"])
    with subprocess.Popen([*cmd, str(output)], stdin=subprocess.PIPE) as proc:
        for i in range(n):
            canvas = frame(studio, dancers, i, title, style, key == "q", preset, scale, labels)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg failed for {output}")
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--title", default="MEGADance  /  Unitree G1")
    parser.add_argument("--style", default="G1")
    parser.add_argument("--view", choices=("both", "reference", "execution"), default="both")
    parser.add_argument("--comment", default="")
    args = parser.parse_args()
    views = {"both": ["q", "ref"], "reference": ["ref"], "execution": ["q"]}
    with TemporaryDirectory() as tmp:
        mesh = Path(tmp) / "mesh.npz"
        build(mesh, 0.75)
        with np.load(mesh) as data:
            tree = dict(data)
    studio = Studio(tree, WIDTH, HEIGHT, samples=4)
    for key in views[args.view]:
        render(args.folder, args.audio, key, args.title, args.style, tree, studio, args.comment)


if __name__ == "__main__":
    main()
