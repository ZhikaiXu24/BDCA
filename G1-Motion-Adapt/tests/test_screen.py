"""Cross-check validation labels, response to missing data, and margin selection."""

import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_recovered_is_still_a_failure_and_limit_is_independent(scripts):
    import screen

    for n in (7, 19, 27):
        assert len(screen.suite(n)) == n
    common = dict(
        profile="trial",
        condition="nominal",
        complete=True,
        upright_at_end=True,
        flags="",
        incl_transition_peak_excess_deg=0.45,
        drift_peak_m=0.66,
    )
    records = [
        common,
        dict(
            common,
            condition="late",
            complete=False,
            flags="threshold_crossed",
            incl_transition_peak_excess_deg=0.0,
            drift_peak_m=6.0,
        ),
    ]
    s = screen.summarize(records)["trial"]
    assert s["complete"] == 1 and s["upright_end"] == 2 and s["no_excess"] == 1
    assert s["max_drift_m"] == 0.66 and s["failed"] == ["late"] and s["review"] == 1


def test_refuse_incomplete_mixed_or_mismatched_screens(scripts, tmp_path):
    from screen import collect

    meta = dict(raw=dict(sha256="a"))
    checks = dict(nominal=dict(delay=1))
    stats = dict(
        condition="nominal",
        profile="raw",
        delay_ticks=1,
        friction_scale=1.0,
        payload_kg=0.0,
        input_sha256="a",
        onnx_sha256="b",
        mujoco="3.12",
    )
    tick = dict(condition="nominal", profile="raw", hz=200, exact_match=True, source_sha256="a")
    (tmp_path / "summary.json").write_text(json.dumps([stats]))

    def write(row):
        (tmp_path / "audit.json").write_text(json.dumps({"results": [row]}))

    data = [(tmp_path, tmp_path)]
    write(tick)
    assert list(collect(data, meta, checks)) == [("nominal", "raw")]
    with pytest.raises(ValueError):
        collect(data * 2, meta, checks)
    with pytest.raises(ValueError):
        collect(data, meta, dict(nominal=dict(delay=2)))
    with pytest.raises(ValueError):
        collect(data, meta, dict(**checks, other=dict(delay=1)))
    for patch in [dict(exact_match=False), dict(hz=50), dict(source_sha256="wrong")]:
        write(dict(tick, **patch))
        with pytest.raises(ValueError):
            collect(data, meta, checks)


def test_reserve_rejects_unsafe_tradeoffs_and_preserves_clean_seed(scripts):
    from limit_pass import select

    def item(peak, duration=0.02, extra=None, flags=(), change=0.12):
        return dict(
            flags=flags,
            delta_cm=change,
            audit=dict(
                peak_excess_deg=peak,
                incl_transition_peak_excess_deg=extra if extra is not None else peak,
                excess_time_any_s=duration,
            ),
        )

    options = {
        "seed": item(0.15),
        "frame": item(0, flags=["degraded_drift_peak_m"]),
        "long": item(0.03, duration=0.04),
        "start": item(0.01, extra=0.28),
    }
    assert select(options) == "seed"
    options.update(first=item(0.05), second=item(0.0, duration=0.0))
    assert select(options) == "second"
    options["seed"] = item(0.0, duration=0.0)
    assert select(options) == "seed"
