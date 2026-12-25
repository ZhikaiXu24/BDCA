"""Converters for numeric 36-column G1 motion files. G1 Moves uses XYZ + XYZW."""

import json
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from .model import FPS, ROOT, check_q, export


def load_csv(path, rate=60, order="xyzw"):
    x = np.loadtxt(path, delimiter=",")
    if order == "xyzw":
        x[:, 3:7] = x[:, [6, 3, 4, 5]]
    elif order != "wxyz":
        raise ValueError("Unknown quaternion convention")
    check_q(x)
    u = np.arange(len(x)) / rate
    v = np.minimum(u[-1], np.arange(round(len(x) * FPS / rate)) / FPS)
    q = CubicSpline(u, x, axis=0)(v)
    q[:, 3:7] = Slerp(u, R.from_quat(x[:, 3:7], scalar_first=True))(v).as_quat(scalar_first=True)
    q[:, :2] -= q[:1, :2].copy()
    return check_q(q)


def prepare(directory, split, out):
    cfg = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    names = set(json.loads((directory / "manifest.json").read_text())["clips"]) - set(
        cfg["exclude_video"]
    )
    dev = set(cfg["dev"])
    if not dev <= names:
        raise ValueError("Unexpected manifest")
    for k in sorted({"dev": dev, "test": names - dev, "all": names}[split]):
        path = out / (k + ".npz")
        if path.exists():
            raise FileExistsError(path)
        export(path, load_csv(directory / (k + ".csv")))


if __name__ == "__main__":
    import argparse

    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--directory", type=Path, default=ROOT / "inputs" / "G1Moves")
    a.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    prepare(**vars(a.parse_args()))
