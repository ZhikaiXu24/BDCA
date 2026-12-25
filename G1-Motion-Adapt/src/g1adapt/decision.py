"""Policy-specific offline candidate admission and ranking.

Every candidate gets its own free simulation. The nominal trace used to choose
a candidate is development evidence. The other conditions are evaluated later.
"""

from dataclasses import asdict

import numpy as np

from .metrics import edit_metrics, measure, motion, valid_len
from .model import FPS, yaw
from .risk import turns
from .sim import first_fall, tilt


def inspect_trace(z):
    s = motion(z)
    v = z["q"]
    t = tilt(v)
    other = (z["contacts"][:, :, 2] > 0).mean() / FPS * len(v)
    count = first_fall(v)
    at_rest = v[-1, 2] > 0.55 and t[-1] < 35.0
    return dict(
        tripped=count < len(v),
        recovered_at_end=bool(count < len(v) and at_rest),
        upright_at_end=bool(at_rest),
        nonfoot_ground_s=other,
        final_z_m=float(v[-1, 2]),
        final_tilt_deg=float(t[-1]),
        ref_turns=[(a / FPS, b / FPS, np.rad2deg(k)) for a, b, k in turns(yaw(z["ref"][s]))],
        executed_turns=[(a / FPS, b / FPS, np.rad2deg(k)) for a, b, k in turns(yaw(v[s]))],
    )


def evaluate(name, summary, trace, original, orig_q, new_q):
    return dict(
        name=name,
        sim=summary,
        outcome=inspect_trace(trace),
        change=edit_metrics(orig_q, new_q),
        execution=measure(trace, original),
    )


def pair_measure(raw, candidate):
    """Same frames when either run tripped the pre-registered failure threshold."""
    common = min(valid_len(raw), valid_len(candidate))
    ref = raw["ref"][motion(raw)]
    return {"raw": measure(raw, ref, common), "adapted": measure(candidate, ref, common)}


def customized(cfg):
    return any(v in ("reduce", "remove") for k, v in asdict(cfg).items() if k != "mode")


def benign(item):
    """An ordinary already-trackable motion may not require any changes."""
    m = item["execution"]
    r = item["change"]
    return bool(
        item["sim"]["complete"]
        and "rmse_rad" in m
        and m["tilt_peak_deg"] < 17
        and m["jerk_mean"] < 265
        and m["self_contact_s"] < 0.04
        and m["saturation_pct"] < 0.003
        and m["zmin_m"] > 0.56
        and r["q_step_max_deg"] < 32
        and r["limit_excess_deg"] < 0.02
        and m["own_yaw_p95_deg"] < 16
        and m["drift_peak_m"] < 0.45 + 0.026 * m["evaluated_s"]
    )


def cost(item, cfg):
    # Lower is preferable. Ranking within a clip, not a safety probability.
    s = item["sim"]
    m = item["execution"]
    e = item["change"]
    if not s["complete"] or "rmse_rad" not in m:
        return 10000.0 - s["completion"] * 100.0
    value = (
        0.030 * m["tilt_peak_deg"]
        + 0.115 * max(0.0, m["tilt_peak_deg"] - 32.0)
        + 0.020 * m["tilt_p95_deg"]
        + 0.12 * m["tilt_gt25_s"]
        + 6.0 * m["saturation_pct"]
        + 0.0012 * m["jerk_mean"]
        + 0.9 * m["energy_proxy"]
        + 0.49 * m["drift_peak_m"]
        + 0.32 * m["drift_mean_m"]
        + 0.35 * m["self_contact_s"]
        + 4.0 * m["floor_other_s"]
        + 6.0 * (m["foot_slip_mps"] or 0.0)
        + 3.0 * m["rmse_rad"]
        + 0.22 * m["orig_kp_cm"]
        + 0.045 * e["edit_cm"]
        + 0.006 * max(0.0, e["q_step_max_deg"] - 16.0)
    )
    if cfg.jumping == "remove":
        value += 1.6 * m["flight_s"] + 7.0 * m["longest_flight_s"] + 0.30 * m["flight_ge80_ms"]
    if cfg.turning == "remove":
        value += 0.45 * len(item["outcome"]["executed_turns"])
    return float(value)


def concerns(row, base, cfg):
    if not row["sim"]["complete"]:
        return ["threshold_crossed"]
    ex = row["execution"]
    ed = row["change"]
    orig = base["execution"]
    if "rmse_rad" not in ex:
        return ["too_short"]
    if row["name"] == "raw":
        return []
    flags = []
    if ed["limit_excess_deg"] > 0.03:
        flags.append("joint_limit")
    if not customized(cfg):
        if ed["edit_cm"] > 5.0 or (ed["pose_corr"] < 0.90 and ed["edit_cm"] > 0.5):
            flags.append("large_pose_edit")
        if ed["spread_ratio"] is not None and ed["spread_ratio"] < 0.85 and ed["edit_cm"] > 0.5:
            flags.append("low_spread")
    if row["outcome"]["nonfoot_ground_s"] > 0.10:
        flags.append("nonfoot_ground")
    if base["sim"]["complete"] and "rmse_rad" in orig:
        if ex["drift_peak_m"] > orig["drift_peak_m"] * 1.25 + 0.20:
            flags.append("drift_regression")
        if ex["tilt_peak_deg"] > max(20.0, orig["tilt_peak_deg"] + 4.0):
            flags.append("tilt_regression")
        if ex["saturation_pct"] > orig["saturation_pct"] + 0.035:
            flags.append("saturation_regression")
        if not customized(cfg) and ex["orig_kp_cm"] > orig["orig_kp_cm"] + 1.35:
            flags.append("character_regression")
    if cfg.turning == "remove" and row["outcome"]["ref_turns"]:
        flags.append("remaining_turn")
    if cfg.turning == "remove" and row["outcome"]["executed_turns"]:
        flags.append("turn_in_execution")
    if cfg.jumping == "remove" and ed["ref_double_flight_s"] > 0.02:
        flags.append("remaining_flight")
    if cfg.jumping == "remove" and ex["longest_flight_s"] >= 0.08:
        flags.append("sustained_flight_in_execution")
    if cfg.high_kick == "remove" and ex["ankle_gap_peak_m"] >= 0.45:
        flags.append("large_height_gap_in_execution")
    if cfg.deep_squat == "remove" and ex["zmin_m"] < 0.60:
        flags.append("low_pelvis_in_execution")
    return flags


def decide(rows, cfg, allow_passthrough=True):
    base = rows[0]
    assert base["name"] == "raw"
    for item in rows:
        item["score"] = cost(item, cfg)
        item["flags"] = concerns(item, base, cfg)
    ok = [x for x in rows[1:] if not x["flags"]]
    chosen = min(ok or rows[1:], key=lambda r: r["score"])
    # Preserve explicit edits for inspection. Never present a rejected file as validated.
    if allow_passthrough and not customized(cfg) and base["sim"]["complete"]:
        if not ok:
            return "raw", "kept_no_acceptable_candidate"
        if benign(base) and chosen["score"] > base["score"] - 0.38:
            return "raw", "kept_low_exposure"
        if chosen["score"] >= base["score"] - 0.035:
            return "raw", "kept_no_net_gain"
    if not chosen["sim"]["complete"]:
        return chosen["name"], "threshold_crossed"
    if chosen["flags"]:
        return chosen["name"], "manual_review"
    return chosen["name"], "completed"
