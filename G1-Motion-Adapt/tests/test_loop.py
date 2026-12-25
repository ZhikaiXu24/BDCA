"""Real policy and physics repeatability. No hardware driver or nonlocal UDP."""

import numpy as np
import pytest

from g1adapt.decision import inspect_trace
from g1adapt.metrics import motion
from g1adapt.model import CFG, model
from g1adapt.pipeline import batch
from g1adapt.refine import Settings
from g1adapt.sim import run


def test_repeatable_nonkinematic_run(tmp_path):
    p = CFG / "motions/walk_turn.npz"
    a, z = run(p, tmp_path / "a", quiet=True)
    b, y = run(p, tmp_path / "b", quiet=True)
    assert a["complete"] and inspect_trace(z)["upright_at_end"]
    assert a["onnx_provider"] == ["CPUExecutionProvider"]
    assert a["physics_steps"] == 4 * (int(z["prefix"]) + int(z["n"]) + int(z["tail"]))
    assert np.array_equal(z["q"], y["q"])
    assert np.array_equal(z["ctrl"], y["ctrl"])
    assert (abs(z["ctrl"]) <= model().actuator_ctrlrange[:, 1] + 1e-5).all()
    assert np.any(np.abs(z["ctrl"]) > 1.0)
    assert z["contacts"][:, :, :2].sum() > 0
    s = motion(z)
    assert np.mean(abs(z["q"][s, 7:] - z["ref"][s, 7:])) > 0.01
    with pytest.raises(ValueError):
        run(p, delay=4)


def test_export_verified_and_protect_existing_output(tmp_path):
    p = CFG / "motions/walk_turn.npz"
    out = tmp_path / "smoke"
    idx = batch(p, out, {"standard": Settings()})
    assert (out / "standard" / "selected.npz").is_file()
    assert (out / idx["standard"]["trace"]).is_file()
    assert idx["standard"]["complete"]
    from g1adapt.readout import make_report

    make_report(out, out / "review")
    assert len((out / "review/regions.csv").read_text("utf-8-sig").splitlines()) == 6
    assert "standard" in (out / "review/summary.md").read_text("utf-8")
    with pytest.raises(FileExistsError):
        batch(p, out, {"standard": Settings()})


def test_guard_keeps_completed_raw_if_edit_trips():
    from g1adapt.decision import decide

    base = {
        "name": "raw",
        "sim": {"complete": True, "completion": 1.0},
        "execution": {},
        "change": {},
    }
    edit = {
        "name": "geometry",
        "sim": {"complete": False, "completion": 0.6},
        "execution": {},
        "change": {},
    }
    selected, reason = decide([base, edit], Settings())
    assert selected == "raw" and reason == "kept_no_acceptable_candidate"
    selected, reason = decide([base, edit], Settings(turning="remove"))
    assert selected == "geometry" and reason == "threshold_crossed"
