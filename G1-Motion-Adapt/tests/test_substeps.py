from g1adapt.model import CFG
from g1adapt.sim import run
from g1adapt.substeps import audit
import pytest


def test_integrate_exact_or_fail_closed():
    s, z = run(CFG / "motions/walk_turn.npz", delay=2, friction=0.8, payload=0.8, quiet=True)
    check = audit(z, s)
    assert check["hz"] == 200 and check["exact_match"]
    assert check["peak_excess_deg"] >= check["peak_excess_50hz_deg"]
    z["q"][3, 7] += 1e-7
    with pytest.raises(ValueError, match="differs"):
        audit(z, s)
