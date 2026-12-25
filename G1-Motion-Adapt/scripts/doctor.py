"""Validate upstream runtimes before a batch, without starting a device bridge."""

import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import g1adapt
from g1adapt.model import BRIDGE, CFG, FPS, GMR, GRIT, ROOT, TRACK, model
from g1adapt.retarget import _gmr_class


def main():
    assert Path(g1adapt.__file__).resolve().is_relative_to(ROOT / "src")
    print("Python", sys.executable)
    print("Source", g1adapt.__file__)
    for repo, rev in [
        (GRIT.parent, "5660177cf63f72803367d1e24eb7385a8cdc877c"),
        (GMR, "25f56db79ac411258b377b6d4ccba0c8ff3372ac"),
    ]:
        assert (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            == rev
        )
        print(repo.name, rev)
    digest = sha256((CFG / TRACK["policy_path"]).read_bytes()).hexdigest()
    assert digest == "39d573e970b7088275ed68ec8a9597fa9c402d98d5ad211991db7d8d0f5a82b9"
    print("ONNX sha256", digest)
    m = model()
    print(
        "Model", m.nq, m.nv, m.nu, FPS, "Hz control,", BRIDGE["freq"]["physical_hz"], "Hz physics"
    )
    print("GMR import", _gmr_class())
    for pkg in ["numpy", "scipy", "mujoco", "mink", "daqp", "onnxruntime", "qpsolvers"]:
        print(pkg, version(pkg))


if __name__ == "__main__":
    main()
