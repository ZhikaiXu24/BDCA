"""Offline Refine pipeline. Export only explicit, traceable recommendations."""

import hashlib
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

from .audit import joint_audit
from .decision import benign, customized, decide, evaluate, pair_measure
from .feedback import guide
from .metrics import motion
from .model import FPS, ROOT, export, read_motion, report
from .refine import Settings, process, adapt, additional_turns
from .sim import run


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def version():
    if not (ROOT / ".git").exists():
        return (
            (ROOT / "REVISION").read_text().strip()
            if (ROOT / "REVISION").is_file()
            else "source archive"
        )

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def prepare(source, path, ik="frames", profile="auto", height=1.75, scale=None):
    """Normalize a source while retaining native GRIT velocity channels for NPZ files."""
    from .retarget import retarget

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    suffix = source.suffix.lower()
    if suffix == ".bvh":
        retarget(source, path, profile=profile, ik=ik, height=height, scale=scale)
    elif suffix == ".npz":
        read_motion(source)
        shutil.copyfile(source, path)
    else:
        raise ValueError("Use a Y-up BVH or G1 GRIT-compatible NPZ")
    if len(read_motion(path)) < FPS // 2:
        raise ValueError("Input must be at least 0.5 seconds")
    return path


def guided(q, z, cfg):
    level = {"light": 0.50, "medium": 1.0, "strong": 1.0}[cfg.mode]
    ground = 1.6 if cfg.jumping == "remove" else 0.0
    return guide(
        q,
        z,
        steer=0.32 * level,
        lean=2.0 * level,
        sigma=3.0,
        protect=True,
        arm=0.0 if ground else 0.20 * level,
        ground=ground,
        lock_heading=cfg.turning != "auto",
    )


def solve(source, root, cfg, baseline=None, method="guided", allow_passthrough=True):
    """Take an existing 50 Hz NPZ. All simulations have identical nominal conditions."""
    if method not in ("direct", "guided"):
        raise ValueError(method)
    root = Path(root)
    root.mkdir(exist_ok=False, parents=True)
    orig = read_motion(source)
    rs, raw = baseline if baseline is not None else run(source, root / "raw", quiet=True)
    if rs["input_sha256"] != sha(source) or (
        rs["delay_ticks"],
        rs["friction_scale"],
        rs["payload_kg"],
    ) != (1, 1.0, 0.0):
        raise ValueError("Mismatched raw trace")
    ref = raw["ref"][motion(raw)]
    rows = [evaluate("raw", rs, raw, ref, orig, orig)]
    traces = {"raw": raw}
    paths = {"raw": source}

    def test(name, q):
        path = root / (name + ".npz")
        if name != "geometry":
            export(path, q)
        ss, z = run(path, root / name, quiet=True)
        if (ss["onnx_sha256"], ss["mujoco"]) != (rs["onnx_sha256"], rs["mujoco"]):
            raise RuntimeError("Policy or physics runtime changed")
        traces[name] = z
        paths[name] = path
        rows.append(evaluate(name, ss, z, ref, orig, read_motion(path)))
        report(root / name / "evaluation.json", rows[-1])
        return ss["complete"]

    geom = process(source, root / "geometry.npz", cfg)
    usable = test("geometry", geom)
    if (
        method == "guided"
        and usable
        and (
            customized(cfg)
            or not benign(rows[0])
            or rows[1]["execution"].get("drift_peak_m", 0.0) > 0.55
        )
    ):
        bias = guided(read_motion(paths["geometry"]), traces["geometry"], cfg)
        if test("guided", bias) and cfg.jumping == "remove":
            # Detect residual short unplanned push-offs in the new rollout.
            last = rows[-1]["execution"]
            if last.get("longest_flight_s", 0.0) > 0.035:
                fix = guide(
                    read_motion(paths["guided"]),
                    traces["guided"],
                    steer=0.0,
                    lean=0.0,
                    protect=True,
                    ground=1.35,
                    lock_heading=cfg.turning != "auto",
                )
                test("grounded", fix)
    elif method == "guided" and not usable:
        # Repair fragile turn/landing couplings by backing off the automatic
        # edits. Explicit category policies are retained. Never blend different yaw plans.
        if cfg.mode != "light":
            alt = Settings(**{**asdict(cfg), "mode": "light"})
            backed = process(source, root / "backoff.npz", alt)
            test("backoff", backed)
    name, status = decide(rows, cfg, allow_passthrough)
    # Only revisit rejected explicit substitutions. Retain both previous candidates.
    extra_turns = []
    if status == "manual_review" and method == "guided" and customized(cfg) and name != "backoff":
        current = next(v for v in rows if v["name"] == name)
        if "turn_in_execution" in current["flags"]:
            actual = traces[name]["q"][motion(traces[name])]
            extra_turns = additional_turns(orig, actual)
            if extra_turns:
                alt, _ = adapt(orig, cfg, extra_turns=extra_turns)
                if test("replanned", alt):
                    revise = guided(read_motion(paths["replanned"]), traces["replanned"], cfg)
                    test("redirected", revise)
                name, status = decide(rows, cfg, allow_passthrough)
        # Bias from residual low-frequency drift. Never translate the target path to hide the error.
        for step, (gain, sigma) in enumerate(((1.35, 1.4), (1.65, 0.85))):
            current = next(v for v in rows if v["name"] == name)
            if status != "manual_review" or "drift_regression" not in current["flags"]:
                break
            fix = guide(
                read_motion(paths[name]),
                traces[name],
                steer=0.0,
                lean=gain,
                sigma=sigma,
                cap=0.055,
                protect=True,
                lock_heading=cfg.turning != "auto",
            )
            test("adjust" + str(step + 1), fix)
            name, status = decide(rows, cfg, allow_passthrough)
    selected = next(item for item in rows if item["name"] == name)
    pair = pair_measure(raw, traces[name])
    dest = root / "selected.npz"
    shutil.copyfile(paths[name], dest)
    if sha(dest) != selected["sim"]["input_sha256"]:
        raise RuntimeError("Result hash mismatch")
    if name == "raw":
        effective = None
    else:
        effective = {**asdict(cfg), "mode": "light" if name == "backoff" else cfg.mode}
    report(root / "joint_audit.json", joint_audit(traces[name]))
    summary = dict(
        request=asdict(cfg),
        effective=effective,
        method=method,
        allow_passthrough=allow_passthrough,
        selected=name,
        status=status,
        proposed_turn_repairs=[
            dict(first=int(a), stop=int(b), arc_rad=float(v)) for a, b, v in extra_turns
        ],
        selected_sha256=sha(dest),
        result="selected.npz",
        baseline_sha256=rs["input_sha256"],
        paired=pair,
        candidates=rows,
    )
    report(root / "comparison.json", summary)
    return summary


def batch(source, out, profiles, method="guided", allow_passthrough=True, **options):
    """Reuse one original-reference run across a set of strength/policy combinations."""
    source = Path(source)
    out = Path(out)
    if not profiles or any(
        not k.replace("_", "").isalnum() or k in ("raw", "inputs", "index") for k in profiles
    ):
        raise ValueError("Use short alphanumeric profile names")
    out.mkdir(exist_ok=False, parents=True)
    report(
        out / "run.json",
        dict(
            input=source.name,
            sha256=sha(source),
            revision=version(),
            method=method,
            allow_passthrough=allow_passthrough,
            retarget=options,
            profiles={name: asdict(cfg) for name, cfg in profiles.items()},
        ),
    )
    orig = prepare(source, out / "raw.npz", **options)
    print("GRIT + MuJoCo baseline", flush=True)
    baseline = run(orig, out / "raw", quiet=True)
    report(out / "raw" / "joint_audit.json", joint_audit(baseline[1]))
    index = {
        "raw": dict(
            path="raw.npz",
            trace="raw/rollout.npz",
            complete=baseline[0]["complete"],
            sha256=baseline[0]["input_sha256"],
        )
    }
    for label, cfg in profiles.items():
        print(label, asdict(cfg), flush=True)
        result = solve(orig, out / label, cfg, baseline, method, allow_passthrough)
        k = result["selected"]
        m = result["paired"]["adapted"]
        chosen = next(x for x in result["candidates"] if x["name"] == k)
        index[label] = dict(
            path=label + "/selected.npz",
            trace=("raw" if k == "raw" else label + "/" + k) + "/rollout.npz",
            complete=chosen["sim"]["complete"],
            selected=k,
            status=result["status"],
            flags=chosen["flags"],
            settings=asdict(cfg),
            effective=result["effective"],
            sha256=result["selected_sha256"],
        )
        report(out / "index.json", index)
        print(
            " ",
            result["status"],
            k,
            chosen["flags"],
            "peak tilt (deg)",
            round(chosen["sim"]["tilt_max_deg"], 2),
            "paired RMSE (rad)",
            m.get("rmse_rad"),
            "drift (m)",
            m.get("drift_peak_m"),
            flush=True,
        )
    return index
