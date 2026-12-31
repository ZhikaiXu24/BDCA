"""Run the GRIT controller in its own Python environment."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g1_motion.balance import compensate

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Grit:
    project: Path
    python: str

    def run(self, module, *args):
        project = self.project.resolve()
        env = os.environ.copy()
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, [ROOT, project / "src", project / "scripts"])),
            CUDA_VISIBLE_DEVICES="",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            LP_NUM_THREADS="2",
        )
        subprocess.run([self.python, "-m", f"g1_motion.{module}", *args], check=True, env=env)

    def screen(self, model, q, output, suite):
        names = [model.joint(i).name for i in range(1, model.njnt)]
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as tmp:
            path = Path(tmp) / "source.npz"
            np.savez(path, qpos=q, joint_names=names, fps=30)
            self.run("simulation", path, output, "--suite", suite)
        return json.loads((output / "screen.json").read_text())

    def guide(self, model, q, fps, folder, settings):
        """Only a completed nominal pilot can supply a meaningful position error."""
        with TemporaryDirectory(dir=folder) as tmp:
            result = self.screen(model, q, Path(tmp), "nominal")[0]
            if not result["complete"]:
                return q, {"status": "skipped_after_fall", "fall_s": result["fall_s"]}
            with np.load(Path(tmp) / "execution.npz") as pilot:
                edited = compensate(model, q, fps, pilot, settings)
        return edited, {"status": "applied", "pilot_review": result["review"]}


def runner(project, python=None):
    if python is None:
        env = project / ".venv" if project == ROOT / "simulation" else Path(
            os.environ.get("G1_ENV", project / ".venv")
        )
        local = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        python = str(local) if local.is_file() else sys.executable
    return Grit(project, python)
