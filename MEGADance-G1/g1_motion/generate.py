"""Run the stock MEGADance models in their own Python environment."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def load_smpl_dependencies():
    """Import legacy Chumpy for the SMPL pickle without patching installed files."""
    import inspect
    from importlib import import_module
    from unittest.mock import patch

    import numpy as np

    aliases = {t.__name__: t for t in (bool, int, float, complex, object, str)}
    aliases["unicode"] = np.str_
    with (
        patch.dict(vars(np), aliases),
        patch.object(inspect, "getargspec", inspect.getfullargspec, create=True),
    ):
        import_module("chumpy")


def generate(upstream, audio, output, genres):
    import numpy as np
    import torch
    from torch.utils.data import default_collate

    # The original modules open Pretrained/, config/ and output/ relative to cwd.
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))
    from models.GPT.dataloader import createDemoDataset, style2s
    from models.GPT.trainer import Trainer
    from utils.load_model import load_model
    from utils.utils import seed_everything

    labels = list(dict.fromkeys(genres or style2s))
    if not set(labels) <= set(style2s):
        raise SystemExit("Choose genres from: " + ", ".join(style2s))
    if not torch.cuda.is_available():
        raise SystemExit("MEGADance requires a CUDA device in the generation environment")

    load_smpl_dependencies()
    seed_everything(seed=42)
    device = torch.device("cuda")
    with TemporaryDirectory() as folder:
        music = Path(folder) / "music"
        music.mkdir()
        shutil.copyfile(audio, music / "track.wav")
        # The official demo describes all genres. Select before running the network.
        dataset = createDemoDataset(root_dir=folder).dataset
        batch = default_collate([dataset[style2s.index(label)] for label in labels])

    model = load_model(Trainer(device=device).to(device), "gpt", 90).eval()
    with torch.no_grad():
        codec = model.fsq
        features, _, poses, velocity, start, _, styles = codec.preprocess(batch, device)
        initial = codec.pose_encode(poses, velocity)
        codes = model.gpt.inference(features[:, ::8], *initial, styles)
        root, pose = codec.pose_decode(*codes)
        # Read the fitted SMPL joints directly, without JSON or pickled intermediates.
        joints = codec.postprocess(pose, root, start)[3][:, :, :22].cpu().numpy()

    output.mkdir(parents=True, exist_ok=True)
    for label, track in zip(labels, joints, strict=True):
        np.save(output / f"{label}.npy", track)
        print(f"{label}: {len(track)} frames at 30 fps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--megadance", type=Path, required=True)
    parser.add_argument("--genres", nargs="+", help="MEGADance style labels, default all")
    args = parser.parse_args()
    generate(args.megadance.resolve(), args.audio.resolve(), args.output.resolve(), args.genres)


if __name__ == "__main__":
    main()
