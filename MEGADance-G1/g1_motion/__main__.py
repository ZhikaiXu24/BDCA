"""Generate or postprocess a 30 fps G1 dance with the grounded V4 pipeline."""

import argparse
import json
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g1_motion.bvh import write_bvh
from g1_motion.check import playback_report
from g1_motion.pipeline import process
from g1_motion.render import compare, render_preview
from g1_motion.retarget import retarget
from g1_motion.robot import robot

FPS = 30


def read_joints(path, audio, duration):
    joints = np.load(path)
    if joints.shape[1:] != (22, 3):
        raise ValueError("Expected global SMPL-22 joints in metres with Y up")
    frames = len(joints)
    if audio:
        with wave.open(str(audio), "rb") as wav:
            frames = min(frames, round(wav.getnframes() * FPS / wav.getframerate()))
    if duration is not None:
        requested = round(duration * FPS)
        if not 16 <= requested <= frames:
            raise ValueError(f"Requested duration is outside the available {frames} frames")
        frames = requested
    # Estimate floor and retarget only the displayed interval.
    return joints[:frames]


def read_original(model, source):
    with np.load(source / "motion.npz") as data:
        names = [model.joint(i).name for i in range(1, model.njnt)]
        if data["joint_names"].tolist() != names or float(data["fps"]) != FPS:
            raise ValueError("Expected a raw 30 fps G1 motion in the bundled joint order")
        return data["qpos"].astype(float)


def export(model, raw, audio, output, args, original=None):
    edited, report = process(model, raw, FPS)
    if args.check:
        report.update(playback_report(model, raw, edited, FPS))
    print(output, json.dumps(report, indent=2), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        write_bvh(stage / "motion.bvh", model, edited, FPS)
        if not args.bvh_only:
            preview = stage / "preview.mp4"
            render_preview(model, edited, FPS, audio, preview)
            if args.compare:
                if original is None:
                    original = stage / "original.mp4"
                    render_preview(model, raw, FPS, audio, original)
                compare(original, preview, stage / "compare.mp4")
        for name in ("motion.bvh", "preview.mp4", "compare.mp4"):
            if (stage / name).exists():
                (stage / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="PCM WAV, SMPL-22 .npy, or raw G1 folder")
    parser.add_argument("output", type=Path, help="New result folder")
    parser.add_argument(
        "--megadance", type=Path, default=Path("../MEGADance"), help="Upstream checkout"
    )
    parser.add_argument(
        "--generator-python", default=sys.executable, help="Python with MEGADance installed"
    )
    parser.add_argument(
        "--genres", nargs="+", help="Styles for WAV generation, e.g. Hiphop Jazz (default all)"
    )
    parser.add_argument(
        "--duration", type=float, help="Seconds to keep from the start of WAV/SMPL input"
    )
    parser.add_argument("--audio", type=Path, help="Matching PCM WAV for a .npy input")
    parser.add_argument(
        "--check", action="store_true", help="Add self-contact and joint-only replay checks"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="Add original-left vs V4-right video")
    mode.add_argument("--bvh-only", action="store_true", help="Skip rendering and FFmpeg")
    args = parser.parse_args()
    source = args.source
    if source.resolve() == args.output.resolve():
        parser.error("Use a separate output directory")
    if source.is_dir():
        if args.duration or args.genres or args.audio:
            parser.error("An original G1 folder already defines its duration, style and audio")
        model = robot()
        preview = source / "preview.mp4"
        export(model, read_original(model, source), preview, args.output, args, original=preview)
    elif source.suffix.lower() == ".npy":
        if args.genres or (not args.audio and not args.bvh_only):
            parser.error(
                "Use --audio or --bvh-only for .npy input. Choose genres during generation"
            )
        model = robot()
        joints = read_joints(source, args.audio, args.duration)
        export(model, retarget(model, joints), args.audio, args.output, args)
    elif source.suffix.lower() == ".wav":
        if args.audio:
            parser.error("The input WAV already supplies the audio")
        with TemporaryDirectory() as folder:
            command = [
                args.generator_python,
                "-m",
                "g1_motion.generate",
                str(source),
                folder,
                "--megadance",
                str(args.megadance),
            ]
            if args.genres:
                command.extend(["--genres", *args.genres])
            subprocess.run(command, check=True)
            model = robot()
            for path in sorted(Path(folder).glob("*.npy")):
                joints = read_joints(path, source, args.duration)
                export(model, retarget(model, joints), source, args.output / path.stem, args)
    else:
        parser.error("Use a PCM WAV file, a .npy file, or an original G1 folder")


if __name__ == "__main__":
    main()
