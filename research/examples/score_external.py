"""Replay the clean XHand and Wuji front-end evaluation on prepared InterHand data."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/zero_shot_frontend_20261210"))
from inference import ZeroShotDecoder
from common import pose_from_rot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Prepared work/expansion/data.npz")
    args = parser.parse_args()
    with np.load(args.data) as data:
        mask = data["usage"] == "test_unseen"
        if mask.sum() != 4053 or set(data["subject"][mask]) != {10, 11, 24, 25, 26}:
            raise ValueError("The test split differs from the five-subject paper protocol.")
        source = data["source"][mask]
        world = data["world_rotations"][mask]
    manifest = ROOT / "experiments/frozen_external_frontend_20261210/freeze.json"
    targets = json.loads(manifest.read_text())["targets"]
    model = ZeroShotDecoder()
    for name in ("xhand", "wuji"):
        rest = np.asarray(targets[name]["rest_m"])
        difference = model.geometry(source, rest) - pose_from_rot(world, rest)
        print(f"{name:6s}  {len(source)} frames  {1000 * np.sqrt(np.mean(difference**2)):.3f} mm coordinate RMSE")


if __name__ == "__main__":
    main()
