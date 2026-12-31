"""Generate or postprocess a 30 fps G1 dance with GRIT screening."""

import argparse
import json
import subprocess
import sys
import wave
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g1_motion.bridge import ROOT, runner
from g1_motion.bvh import write_bvh
from g1_motion.check import dense_contacts, playback_report
from g1_motion.expression import LEVELS
from g1_motion.groove import DEFAULT, V5, Settings
from g1_motion.pipeline import describe, edit
from g1_motion.render import render_preview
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


def options(args):
    return Settings(
        expression=args.expression,
        turning=args.turning,
        jumping=args.jumping,
        high_kick=args.high_kick,
        deep_squat=args.deep_squat,
    )


def export(model, raw, audio, output, args):
    if any((output / p).exists() for p in ("result.json", "motion.bvh", "grit.npz", "v5", "v6")):
        raise FileExistsError(f"Use a new output folder to keep screening results paired: {output}")
    settings = options(args)
    grit = runner(args.adapt, args.grit_python) if args.suite != "off" else None
    output.mkdir(parents=True, exist_ok=True)
    results = {"version": "v6", "effective": asdict(settings), "suite": args.suite}
    results["audio"] = audio.name if audio else None
    with TemporaryDirectory(dir=output) as folder:
        stage = Path(folder)
        versions = {"v5": V5(), "v6": settings} if args.compare else {"v6": settings}
        for name, cfg in versions.items():
            target = stage / name if args.compare else stage
            target.mkdir(exist_ok=True)
            q, stance = edit(model, raw, FPS, cfg, audio)
            if grit:
                q, guidance = grit.guide(model, q, FPS, stage, cfg)
            else:
                guidance = {"status": "off"}
            report = describe(model, raw, q, stance, FPS)
            report["effective"] = asdict(cfg)
            report["guidance"] = guidance
            if args.check:
                report.update(playback_report(model, raw, q, FPS))
            write_bvh(target / "motion.bvh", model, q, FPS)
            if grit:
                stats = grit.screen(model, q, target, args.suite)
                report["review"] = {s["condition"]: s["review"] for s in stats if s["review"]}
                report["reference_contacts"] = dense_contacts(model, q)
                report["passed_screen"] = not (report["review"] or report["reference_contacts"])
            else:
                report["passed_screen"] = False
            report["full_passed"] = args.suite == "full" and report["passed_screen"]
            results[name] = report
            if not args.no_render and not args.compare:
                render_preview(model, q, FPS, audio, target / "preview.mp4")
        print(output, json.dumps(results, indent=2), flush=True)
        if not args.bvh_only:
            (stage / "result.json").write_text(json.dumps(results, indent=2) + "\n")
        if args.compare and not args.no_render:
            grit.run("stage", stage, audio)
        for source in stage.rglob("*"):
            if source.is_file():
                path = output / source.relative_to(stage)
                path.parent.mkdir(parents=True, exist_ok=True)
                source.replace(path)


def arguments(argv=None):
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
        "--genres", nargs="+", help="Styles for WAV generation, e.g. Hiphop Jazz (default Hiphop)"
    )
    parser.add_argument(
        "--duration", type=float, help="Seconds to keep from the start of WAV/SMPL input"
    )
    parser.add_argument("--audio", type=Path, help="Matching PCM WAV for .npy or a G1 folder")
    parser.add_argument(
        "--check", action="store_true", help="Add self-contact and joint-only replay checks"
    )
    parser.add_argument(
        "--expression",
        choices=LEVELS,
        default=DEFAULT.expression,
        help="Local motion enhancement, independent of contact correction (default natural)",
    )
    parser.add_argument("--turning", choices=("preserve", "limit"), default="preserve")
    parser.add_argument("--jumping", choices=("remove", "reduce", "preserve"), default="remove")
    parser.add_argument("--high-kick", choices=("auto", "reduce", "preserve"), default="auto")
    parser.add_argument("--deep-squat", choices=("auto", "reduce", "preserve"), default="auto")
    parser.add_argument(
        "--suite",
        choices=("off", "nominal", "stress", "full"),
        default="full",
        help="off skips both pilot correction and GRIT evaluation",
    )
    parser.add_argument("--adapt", type=Path, default=ROOT / "simulation")
    parser.add_argument("--grit-python", help="Python interpreter for GRIT simulation")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Add the V5 baseline and render the paired references and executions",
    )
    parser.add_argument(
        "--no-render", action="store_true", help="Keep inputs and test results without rendering"
    )
    parser.add_argument(
        "--bvh-only", action="store_true", help="Geometry only, without GRIT or video"
    )
    args = parser.parse_args(argv)
    if args.bvh_only:
        if args.compare:
            parser.error("--bvh-only cannot be combined with --compare")
        args.suite = "off"
        args.no_render = True
    if args.suite == "off" and args.compare:
        parser.error("--compare requires the nominal, stress or full suite")
    source = args.source
    if source.resolve() == args.output.resolve():
        parser.error("Use a separate output directory")
    if source.is_dir():
        if args.duration or args.genres:
            parser.error("An original G1 folder already defines its duration and style")
    elif source.suffix.lower() == ".npy":
        if args.genres or (not args.audio and not args.no_render):
            parser.error(
                "Use --audio or --no-render for .npy input. Choose genres during generation"
            )
    elif source.suffix.lower() == ".wav":
        if args.audio:
            parser.error("The input WAV already supplies the audio")
    else:
        parser.error("Use a PCM WAV file, a .npy file, or an original G1 folder")
    return args


def main():
    args = arguments()
    source = args.source
    if source.is_dir():
        model = robot()
        preview = args.audio or source / "preview.mp4"
        if args.audio is None and not preview.exists():
            if not args.no_render:
                raise ValueError(
                    "Provide --audio or use --no-render for a folder without preview.mp4"
                )
            preview = None
        export(model, read_original(model, source), preview, args.output, args)
    elif source.suffix.lower() == ".npy":
        model = robot()
        joints = read_joints(source, args.audio, args.duration)
        export(model, retarget(model, joints), args.audio, args.output, args)
    else:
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
            command.extend(["--genres", *(args.genres or ["Hiphop"])])
            subprocess.run(command, check=True)
            model = robot()
            for path in sorted(Path(folder).glob("*.npy")):
                joints = read_joints(path, source, args.duration)
                export(model, retarget(model, joints), source, args.output / path.stem, args)


if __name__ == "__main__":
    main()
