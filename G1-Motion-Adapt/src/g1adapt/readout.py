"""Generate a portable Chinese engineering note and body-region CSVs for a run."""

import csv
import json
from pathlib import Path
from collections import Counter
import numpy as np

from .metrics import motion, valid_len
from .model import FPS, NAMES
from .pipeline import sha
from .risk import GROUPS

REGIONS = {
    "left_leg": "左腿",
    "right_leg": "右腿",
    "waist": "腰部",
    "left_arm": "左臂",
    "right_arm": "右臂",
}
FEATURES = {
    "base_fast": "骨盆平移速度",
    "base_jerk": "骨盆平移加速度",
    "lean": "骨盆倾斜",
    "wide": "宽步",
    "spin": "快速转向",
    "turn": "持续转身",
    "jump": "疑似腾空",
    "deep": "下沉",
    "left_lift": "左侧抬脚",
    "right_lift": "右侧抬脚",
}
for key, part in REGIONS.items():
    FEATURES[key + "_fast"] = part + "速度或加速度"
    FEATURES[key + "_rom"] = part + "接近行程边界"


def read(file):
    return json.loads(file.read_text("utf-8"))


def write_rows(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)


def trace(root, row):
    path = root / row["trace"]
    h = sha(root / row["path"])
    if h != row.get("sha256", h) or read(path.parent / "summary.json")["input_sha256"] != h:
        raise ValueError("Mismatched trace and reference")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in ("prefix", "n", "q", "ref")}


def body(name, raw, current, durations):
    n = min(valid_len(raw), valid_len(current))
    rows = []
    a, b = [z["ref"][motion(z), 7:] for z in (raw, current)]
    for k, sl in GROUPS.items():
        old_step = np.rad2deg(np.abs(np.diff(a[:, sl], axis=0)))
        t, j = np.unravel_index(old_step.argmax(), old_step.shape)
        new_step = np.rad2deg(np.abs(np.diff(b[:, sl], axis=0)))
        errors = []
        for z in [raw, current]:
            err = (z["q"][motion(z), 7:] - z["ref"][motion(z), 7:])[:n, sl]
            errors.append(round(float(np.mean(err**2) ** 0.5), 5) if n else "")
        rows.append(
            [
                name,
                REGIONS[k],
                round(durations[k + "_fast"], 2),
                round(durations[k + "_rom"], 2),
                NAMES[sl.start + j],
                (t + 1) / FPS,
                round(old_step.max(), 3),
                round(new_step.max(), 3),
                round(np.rad2deg(abs(a[:, sl] - b[:, sl])).mean(), 4),
                n / FPS,
                *errors,
            ]
        )
    return rows


def make_report(root, out):
    root = Path(root)
    out = Path(out)
    idx = read(root / "index.json")
    raw = trace(root, idx["raw"])
    first = next(k for k in idx if k != "raw")
    info = read(root / first / "geometry.events.json")
    duration = Counter()
    events = [
        [
            "筛查项目",
            "内部名称",
            "起点 (s)",
            "终点不含 (s)",
            "峰值时刻 (s)",
            "权重峰值",
            "区域内峰值关节",
        ]
    ]
    for e in info["events"]:
        f = e["feature"]
        duration[f] += e["end"] - e["start"]
        events.append(
            [FEATURES.get(f, f), f, e["start"], e["end"], e["peak_s"], e["exposure"], e["joint"]]
        )
    regions = [
        [
            "方案",
            "身体区域",
            "原参考高动态 (s)",
            "原参考近边界 (s)",
            "原参考最大单步所在关节",
            "单步终点 (s)",
            "原参考最大单步 (度)",
            "新参考最大单步 (度)",
            "参考平均改动 (度)",
            "共同有效 (s)",
            "原版跟踪 RMSE (rad)",
            "新版跟踪 RMSE (rad)",
        ]
    ]
    note = [
        "# G1 舞蹈闭环复核",
        "",
        f"参考全长 {info['duration_s']:.2f} 秒。采用同一套 GRIT 和 G1 MuJoCo 模型。仅用于离线仿真。",
        "",
        "## 原动作筛查",
        "",
        "以下时长为连续风险权重达到 0.35 的区间之和。各类可能重叠，包含前后平滑区间。高动态和接近行程边界分开统计。",
        "",
        " | ".join(["区域", "高动态 (s)", "近行程边界 (s)"]),
        "---|---:|---:",
    ]
    for k, p in REGIONS.items():
        note.append(f"{p} | {duration[k + '_fast']:.2f} | {duration[k + '_rom']:.2f}")
    turns = info["turns"]
    note += ["", "检测到的持续转身按展开后的骨盆朝向估计。", ""]
    if turns:
        for t in turns:
            note.append(f"- {t['start']:.2f} 至 {t['end']:.2f} 秒，累计 {t['degrees']:+.1f}°。")
    else:
        note.append("未检测到连续大角度转身。")
    note += [
        "",
        "## 执行结果",
        "",
        "全程判定包含准备和收势。任一条件连续满足 3 帧即触发判据，条件为骨盆低于 0.42 m 或倾角大于 65°。站立舞蹈有意深弯时可能误触。",
        "",
        "方案 | 选择 | 状态 | 判据内舞蹈 (s) | 倾角峰值 (°) | 最大水平偏差 (m) | 跟踪 RMSE (rad) | 相对原舞 (cm) | 参考相关",
        "---|---|---|---:|---:|---:|---:|---:|---:",
    ]
    checks = []

    def num(x, n=2):
        return f"{x:.{n}f}" if x is not None else "—"

    for name, item in idx.items():
        folder = first if name == "raw" else name
        chosen = item.get("selected", "raw")
        rec = read(root / folder / "comparison.json")
        s = next(v for v in rec["candidates"] if v["name"] == chosen)
        measure = s["execution"]
        stat = item.get("status", "completed" if item["complete"] else "threshold_crossed")
        note.append(
            " | ".join(
                [
                    name,
                    chosen,
                    stat,
                    num(measure["evaluated_s"]),
                    num(measure.get("tilt_peak_deg")),
                    num(measure.get("drift_peak_m")),
                    num(measure.get("rmse_rad"), 3),
                    num(measure.get("orig_kp_cm")),
                    num(s["change"]["pose_corr"], 3),
                ]
            )
        )
        info_audit = read(root / name / "joint_audit.json")["summary"]
        notes = []
        if s["sim"]["first_fall_s"] is not None:
            notes.append(f"首次触发 {s['sim']['first_fall_s']:.2f} s")
        if item.get("flags"):
            notes.append(", ".join(item["flags"]))
        notes.extend(
            [
                f"50 Hz 实际关节最大越界 {info_audit['q_excess_peak_deg']:.3f}°",
                f"目标超范围 {info_audit['target_outside_samples']} 个关节采样",
                f"控制限幅 {info_audit['saturated_ticks']} 个关节子步",
            ]
        )
        checks.append("- " + name + "　" + "，".join(notes) + "。")
        if name != "raw":
            regions.extend(body(name, raw, trace(root, item), duration))
    note += [
        "",
        "表中误差以各自的有效执行时段计算。两版长度不同时，按 comparison.json 中的 paired 或 regions.csv 比较相同区间。水平偏差和跟踪误差以各自参考为准。相对原舞列比较实际与未编辑参考的 12 个关键点，减去骨盆平移，保留朝向。",
        "",
        "## 边界与待复核项",
        "",
        *checks,
        "",
        "即使状态为 completed，仍需核对越界、接触和视频。目标指 GRIT 的 PD 设定值，反馈取实际仿真状态。50 Hz 状态可能遗漏 5 ms 物理步内的峰值，可另运行 scripts/physics_audit.py。不得直接下发电机。",
        "",
        "kept 开头表示沿用原版。backoff 表示降档。manual_review 或 threshold_crossed 表示待复核。index.json 内的 effective 为实际采用设置。",
        "",
        "[各部位的参考改动与同段误差](regions.csv) · [原动作风险时间段](events.csv)",
    ]
    out.mkdir(exist_ok=False, parents=True)
    write_rows(out / "events.csv", events)
    write_rows(out / "regions.csv", regions)
    (out / "summary.md").write_text("\n".join(note) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    make_report(**vars(p.parse_args()))
