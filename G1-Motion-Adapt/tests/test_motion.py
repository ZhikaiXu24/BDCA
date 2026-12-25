"""Reference-space invariants. Synthetic cases have no dependency on the exhibit."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from g1adapt import model as M
from g1adapt.feedback import guide
from g1adapt.geometry import collision_fix
from g1adapt.metrics import edit_metrics, flight_stats
from g1adapt.refine import Settings, adapt
from g1adapt.risk import analyze, turns
from g1adapt.sim import first_fall


def stand(n=201):
    q = np.zeros((n, 36))
    q[:, 3] = 1.0
    q[:, 7:] = M.HOME
    q[:, 2] -= M.soles(q).min()
    return q


def turn(degrees=360):
    q = stand()
    y = M.window(np.arange(len(q)), 42, 155) * degrees
    q[:, 3:7] = R.from_euler("z", y, degrees=True).as_quat(scalar_first=True)
    q[::3, 3:7] *= -1
    return q


def test_joint_names():
    m = M.model()
    assert len(set(M.NAMES)) == m.nu == 29
    assert np.array_equal(np.array(M.ORDER)[M.BACK], np.arange(29))
    assert m.opt.timestep == 0.005
    assert m.jnt_type[0] == 0 and M.FPS == 50


def test_stationary_and_symmetry():
    q = stand()
    s = M.soles(q)
    assert np.max(abs(s)) < 1e-6
    r = analyze(q)
    assert not r["turns"] and r["signals"]["jump"].max() == 0.0
    out, _ = adapt(q)
    assert np.max(abs(out - q)) < 1e-6


@pytest.mark.parametrize("angle", [360, -360, 155, -210])
def test_turn_plan(angle):
    q = turn(angle)
    assert len(turns(M.yaw(q))) == 1
    for option, k in [("preserve", 1), ("reduce", 0.5), ("remove", 0)]:
        out, _ = adapt(q, Settings(turning=option))
        assert len(out) == len(q)
        delta = np.rad2deg(M.yaw(out)[-1] - M.yaw(out)[0])
        assert abs(delta - k * angle) < 1.0
        assert abs(np.diff(M.yaw(out))).max() < 0.16


def test_spurious_wrap_not_turn():
    q = turn(40)
    q[:, 3:7] = (R.from_euler("z", 170, degrees=True) * M.rot(q)).as_quat(scalar_first=True)
    assert not turns(M.yaw(q))


def test_jump_is_not_high_step():
    q = stand()
    q[60:130, 7] -= 0.9
    assert analyze(q)["signals"]["jump"].max() == 0.0
    q = stand()
    q[:, 2] += 0.11 * np.exp(-(((np.arange(len(q)) - 100) / 8.0) ** 2))
    assert analyze(q)["signals"]["jump"].max() > 0.75
    out, _ = adapt(q, Settings(jumping="remove"))
    assert M.soles(out).min(1).max() < 0.025


def test_not_modifying_physics():
    m = M.fkmodel()
    margin = m.geom_margin.copy()
    collision_fix(stand(30), 1.0)
    assert np.array_equal(margin, m.geom_margin)
    assert np.array_equal(M.model().geom_margin, margin)


def test_motion_roundtrip(tmp_path):
    q = turn()
    f = tmp_path / "motion.npz"
    M.export(f, q)
    a = M.read_motion(f)
    assert np.allclose(a[:, 7:], q[:, 7:])
    assert np.max(abs(M.yaw(a) - M.yaw(q))) < 1e-5
    assert edit_metrics(q, a)["edit_cm"] < 1.0e-4
    with np.load(f) as z:
        assert z["body_pos_w"].shape == (len(q), 30, 3)
        assert np.max(abs(z["body_ang_vel_w"])) < 6.0
    with pytest.raises(ValueError):
        M.check_q(q[:, :35])
    q[1, 2] = np.nan
    with pytest.raises(ValueError):
        M.check_q(q)


def test_heading_lock():
    q = turn()
    a = q.copy()
    a[:, 0] += 0.1 * np.sin(np.arange(len(q)) * 0.05)
    a[:, 3:7] = (R.from_euler("z", 0.34) * M.rot(q)).as_quat(scalar_first=True)
    sim = dict(n=len(q), prefix=0, ref=q, q=a)
    out = guide(q, sim, lock_heading=True)
    assert np.max(abs(M.yaw(q) - M.yaw(out))) < 1e-5


def test_tripwire_and_contact_clock():
    q = stand(90)
    q[8:10, 2] = 0.4
    assert first_fall(q) == 90
    q[42:45, 2] = 0.4
    assert first_fall(q) == 42
    contact = np.ones((12, 4, 4), int)
    contact[2:6, :, :2] = 0
    assert flight_stats(contact) == dict(longest_flight_s=0.08, flight_ge80_ms=1)


def test_bad_settings_fail_closed():
    with pytest.raises(ValueError):
        Settings(turning="off")
    with pytest.raises(ValueError):
        Settings(mode="extreme")


def test_fractional_resampling_at_exact_endpoint(monkeypatch):
    monkeypatch.syspath_prepend(str(M.ROOT / "scripts"))
    from bench import speedup

    q = stand(1864)
    t = speedup(q, 1.35)
    assert len(t) == 1381 and np.allclose(t[-1], q[-1])
    with pytest.raises(ValueError):
        speedup(q, 0)


def test_motion_exposure_reports_control_ticks_separately():
    from g1adapt.audit import joint_audit

    q = stand()
    z = dict(
        prefix=0,
        n=len(q),
        q=q.copy(),
        ref=q,
        ctrl=np.zeros((len(q), 4, 29)),
        target=q[:, 7:].copy(),
        v=np.zeros((len(q), 35)),
    )
    z["ctrl"][0, 2, 0] = M.fkmodel().actuator_ctrlrange[0, 1]
    z["target"][3, 0] = 10.0
    a = joint_audit(z)["summary"]
    assert (a["saturated_ticks"], a["target_outside_samples"], a["q_limit_samples"]) == (1, 1, 0)


def test_secondary_turn_requires_source_evidence():
    from g1adapt.refine import additional_turns

    # Unhandled 95 degrees that overshot in execution. Never remove an unrelated gesture.
    src = turn(95)
    act = turn(125)
    assert not additional_turns(turn(0), act)
    assert not additional_turns(turn(-95), act)
    assert not additional_turns(turn(180), act)
    extra = additional_turns(src, act)
    assert len(extra) == 1
    z, _ = adapt(src, Settings(turning="remove"), extra_turns=extra)
    assert abs(np.rad2deg(M.yaw(z)[-1])) < 5.0
    with pytest.raises(ValueError):
        adapt(src, Settings(turning="preserve"), extra_turns=extra)
