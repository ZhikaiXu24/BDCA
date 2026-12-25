"""Optional post-selection validation. Keep every frozen motion and every failure unchanged."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml
from paired import evaluate
from physics_audit import audit_run
from g1adapt.decision import concerns
from g1adapt.metrics import measure, motion
from g1adapt.model import ROOT, report
from g1adapt.pipeline import sha, version
from g1adapt.refine import Settings


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def suite(count):
    files = {
        7: ["evaluation"],
        19: ["evaluation", "interaction"],
        27: ["evaluation", "interaction", "margin_test"],
    }[count]
    settings = {}
    for name in files:
        settings.update(yaml.safe_load((ROOT / "configs" / (name + ".yaml")).read_text()))
    if len(settings) != count:
        raise ValueError("Condition names overlap or the suite is incomplete")
    return settings


def collect(data, meta, checks):
    """Validate run provenance and demand an exact one-to-one condition and file grid."""
    lookup = {}
    for paired, ticks in data:
        traces = read(paired / "summary.json")
        audits = read(ticks / "audit.json")["results"]
        table = {(r["condition"], r["profile"]): r for r in audits}
        if len(table) != len(audits) or len(table) != len(traces):
            raise ValueError("Incomplete or duplicate physical audit")
        for entry in traces:
            c, k = entry["condition"], entry["profile"]
            one = table[c, k]
            expected = checks[c]
            if (c, k) in lookup:
                raise ValueError("Repeated condition")
            if (entry["delay_ticks"], entry["friction_scale"], entry["payload_kg"]) != (
                expected.get("delay", 1),
                expected.get("friction", 1.0),
                expected.get("payload", 0.0),
            ):
                raise ValueError("Different condition settings")
            if (
                not one["exact_match"]
                or one["hz"] != 200
                or not (entry["input_sha256"] == one["source_sha256"] == meta[k]["sha256"])
            ):
                raise ValueError("Mismatched motion or audit")
            lookup[c, k] = (entry, one, paired)
    if set(lookup) != {(c, k) for c in checks for k in meta}:
        raise ValueError("Missing or additional motion/condition")
    if len({(i["onnx_sha256"], i["mujoco"]) for i, _, _ in lookup.values()}) != 1:
        raise ValueError("Policy or MuJoCo version changed")
    return lookup


def findings(root, idx, checks, data):
    lookup = collect(data, idx, checks)
    edits = {}
    for k, s in idx.items():
        if k == "raw":
            continue
        detail = read(root / k / "comparison.json")
        if (
            s["sha256"] != detail["selected_sha256"]
            or detail["baseline_sha256"] != idx["raw"]["sha256"]
        ):
            raise ValueError("Recommendation does not match comparison")
        edits[k] = next(r["change"] for r in detail["candidates"] if r["name"] == s["selected"])
    rows = []
    for c in checks:
        base, _, _ = lookup[c, "raw"]
        base_row = dict(sim=base, execution=base["paired"]["raw"])
        for k, item in idx.items():
            sim, tick, where = lookup[c, k]
            m = sim["paired"]["adapted"]
            # paired.py deliberately truncates both metrics after either trigger.
            # For admission a successful run must be checked in its entirety.
            if sim["complete"] and not base["complete"]:
                with (
                    np.load(where / c / "raw" / "rollout.npz") as source,
                    np.load(where / c / k / "rollout.npz") as trial,
                ):
                    m = measure(dict(trial), source["ref"][motion(source)])
            if k == "raw":
                flags = [] if sim["complete"] else ["threshold_crossed"]
            else:
                cfg = Settings(**item["settings"])
                result = dict(
                    name=item["selected"], sim=sim, execution=m, outcome=sim, change=edits[k]
                )
                flags = concerns(result, base_row, cfg)
                if cfg.turning == "preserve" and sim["ref_turns"] and not sim["executed_turns"]:
                    flags.append("no_realized_turn")
            if not sim["upright_at_end"]:
                flags.append("not_upright_at_end")
            rows.append(
                dict(
                    condition=c,
                    profile=k,
                    reference_sha256=item["sha256"],
                    delay_ms=5 * sim["delay_ticks"],
                    friction=sim["friction_scale"],
                    payload_kg=sim["payload_kg"],
                    complete=sim["complete"],
                    first_crossing_s=sim["first_fall_s"],
                    upright_at_end=sim["upright_at_end"],
                    flags=" ".join(flags),
                    measured_s=m["evaluated_s"],
                    drift_peak_m=m.get("drift_peak_m"),
                    tilt_peak_deg=m.get("tilt_peak_deg"),
                    full_peak_tilt_deg=sim["tilt_max_deg"],
                    full_min_z_m=sim["root_z_min"],
                    orig_kp_cm=m.get("orig_kp_cm"),
                    rmse_rad=m.get("rmse_rad"),
                    actual_turns=len(sim["executed_turns"]),
                    longest_flight_s=m.get("longest_flight_s"),
                    ankle_gap_m=m.get("ankle_gap_peak_m"),
                    min_z_m=m.get("zmin_m"),
                    min_margin_deg=tick["min_margin_deg"],
                    peak_excess_deg=tick["peak_excess_deg"],
                    nearest_joint=tick["peak_joint"],
                    closest_s=tick["closest_after_s"],
                    incl_transition_peak_excess_deg=tick["incl_transition_peak_excess_deg"],
                )
            )
    return rows


def summarize(rows):
    groups = {}
    for k in dict.fromkeys(r["profile"] for r in rows):
        sub = [r for r in rows if r["profile"] == k]
        ok = [r for r in sub if r["complete"]]
        groups[k] = dict(
            total=len(sub),
            complete=len(ok),
            upright_end=sum(r["upright_at_end"] for r in sub),
            review=sum(bool(r["flags"]) for r in sub),
            no_excess=sum(r["incl_transition_peak_excess_deg"] <= 0 for r in sub),
            peak_excess_deg=max(r["incl_transition_peak_excess_deg"] for r in sub),
            max_drift_m=max(
                (r["drift_peak_m"] for r in ok if r["drift_peak_m"] is not None), default=None
            ),
            failed=[r["condition"] for r in sub if not r["complete"]],
        )
    return groups


def publish(out, root, rows, settings, data):
    result = summarize(rows)
    report(
        out / "screen.json",
        dict(version=version(), source=root, inputs=data, conditions=settings, profiles=result),
    )
    with (out / "checks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# 多条件闭环复核",
        "",
        f"每个文件固定后各跑 {len(settings)} 个条件。所有方案共用同一物理设置和策略，未根据压力测试换文件。仅供仿真。",
        "",
        "方案 | 判据内完成 | 末帧直立 | 待复核条件 | 无关节越界 | 最大越界 | 完成时最差偏差",
        "---|---:|---:|---:|---:|---:|---:",
    ]
    for k, s in result.items():
        val = "—" if s["max_drift_m"] is None else f"{s['max_drift_m']:.3f} m"
        lines.append(
            f"{k} | {s['complete']}/{s['total']} | {s['upright_end']} | {s['review']} | {s['no_excess']} | {s['peak_excess_deg']:.3f}° | {val}"
        )
    lines += [
        "",
        "待复核包括失稳、事件替换未达到目标或跟踪明显恶化等。关节越界按 200 Hz 物理步和 XML 行程单独核查，含准备与结束。未越界不能代替真机验收。",
        "",
        "## 待复核条件",
        "",
    ]
    for r in rows:
        if r["flags"]:
            t = r["first_crossing_s"]
            note = (
                ""
                if t is None
                else f"。首次触发 {t:.2f} s，末帧" + ("直立" if r["upright_at_end"] else "未站稳")
            )
            lines.append(f"- {r['profile']} · {r['condition']} · {r['flags']}{note}")
    if not any(x["review"] for x in result.values()):
        lines.append("未触发运动筛查标记。仍需核查关节余量及场地。")
    elif any(v["review"] for k, v in result.items() if k != "raw"):
        lines += [
            "",
            "## 建议",
            "",
            "先查首次触发时刻、关节行程和地面接触。保持测试条件不变，一次只调整一个动作策略再复核。",
        ]
        idx = read(root / "index.json")
        if any(
            v["review"] and idx[k]["settings"]["turning"] == "preserve"
            for k, v in result.items()
            if k != "raw"
        ):
            lines.append(
                "有待复核的版本锁定了转向。若仍要保留整圈，可先试转向自动，允许小幅朝向补偿，再比较实际转角和支撑。"
            )
        if any("sustained_flight_in_execution" in r["flags"] for r in rows):
            lines.append(
                "跳跃替换后仍有持续无接触。检查实际足底接触，可试配合低抬腿或较强的整身优化。"
            )
    lines += [
        "",
        "## 条件说明",
        "",
        "delay 按 5 ms 一步计，friction 是基准切向摩擦倍率，payload 是躯干附加质量 kg。未指定时分别取 1 步、1 倍和 0 kg。测试条件及逐条数据见 [checks.csv](checks.csv)。",
        "",
        "表中最大走偏只统计完整通过的舞蹈段。触发判据的文件仍保留全程轨迹，误差只统计有效前缀。full_peak_tilt_deg 和 full_min_z_m 保留含失稳后的极值。",
        "",
    ]
    (out / "screen.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def screen(root, out, count=19, workers=3, reuse=None):
    idx = read(root / "index.json")
    if len(idx) < 2 or "raw" not in idx:
        raise ValueError("Need an unedited reference and a candidate")
    checks = suite(count)
    for k, item in idx.items():
        if sha(root / item["path"]) != item["sha256"]:
            raise ValueError("Reference changed " + k)
    out.mkdir(exist_ok=False, parents=True)
    if reuse:
        data = reuse
    else:
        paired = out / "rollouts"
        ticks = out / "ticks"
        jobs = [
            (c, cfg, k, "raw", root / row["path"], paired)
            for c, cfg in checks.items()
            for k, row in idx.items()
        ]
        evaluate(paired, jobs, workers)
        audit_run(paired, ticks, workers)
        data = [(paired, ticks)]
    return publish(out, root, findings(root, idx, checks, data), checks, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Completed batch created by scripts/run.sh")
    p.add_argument("out", type=Path)
    p.add_argument("--conditions", type=int, choices=[7, 19, 27], default=19)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--reuse",
        nargs=2,
        action="append",
        type=Path,
        metavar=("PAIRED", "TICKS"),
        help="Recheck results of previously executed paired.py and physics_audit.py",
    )
    args = p.parse_args()
    result = screen(args.root, args.out, args.conditions, args.workers, args.reuse)
    print(json.dumps(result, indent=2))
    if any(s["review"] for name, s in result.items() if name != "raw"):
        raise SystemExit(2)
