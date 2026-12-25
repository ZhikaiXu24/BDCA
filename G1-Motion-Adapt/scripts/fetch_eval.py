"""Download only numeric retarget data from G1 Moves (exptech, CC BY 4.0)."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from g1adapt.model import ROOT


def fetch(root, split, capture=False):
    cfg = yaml.safe_load((ROOT / "configs/splits.yaml").read_text())
    base = f"https://huggingface.co/datasets/{cfg['dataset']}/resolve/{cfg['revision']}/"
    root.mkdir(parents=True, exist_ok=True)

    def get(name, path):
        if path.is_file():
            return
        temp = path.with_suffix(path.suffix + ".part")
        try:
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "3",
                    "--retry-delay",
                    "2",
                    "--max-time",
                    "90",
                    base + name,
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    get("manifest.json", root / "manifest.json")
    data = json.loads((root / "manifest.json").read_text())["clips"]
    names = [
        k
        for k in sorted(data)
        if k not in cfg["exclude_video"]
        and ((k in cfg["dev"]) == (split == "dev") or split == "all")
    ]

    def process(k):
        d = data[k]
        assert d["source"] == "mocap"
        if capture and k in ("J_Dance5_Hype", "B_DadDance", "B_SpinKarate"):
            (root / "capture").mkdir(exist_ok=True)
            clip = root / "capture" / (k + ".bvh")
            get(d["category"] + "/" + k + "/capture/" + k + ".bvh", clip)
            if clip.stat().st_size != d["file_sizes"]["bvh"]:
                raise ValueError(f"Invalid file {clip}")
        p = root / (k + ".csv")
        get(d["category"] + "/" + k + "/retarget/" + k + ".csv", p)
        x = np.loadtxt(p, delimiter=",")
        if x.shape != (d["frames"], 36) or not np.all(np.isfinite(x)) or d["fps"] != 60:
            raise ValueError(f"Unexpected file: {p} {x.shape}")
        if not np.allclose(np.linalg.norm(x[:, 3:7], axis=1), 1, atol=1e-3):
            raise ValueError("Invalid quaternion")
        print(k, x.shape, flush=True)
        return hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name

    with ThreadPoolExecutor(max_workers=3) as pool:
        lines = list(pool.map(process, names))
    (root / (split + ".sha256")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "inputs" / "G1Moves")
    p.add_argument("--split", choices=["dev", "test", "all"], default="all")
    p.add_argument("--capture", action="store_true")
    fetch(**vars(p.parse_args()))
