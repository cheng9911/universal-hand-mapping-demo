"""Predict wrist-relative joint origins for one canonical pose or a batch."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "multi_robot_condition_training_20261030"
EXPERIMENTS = ROOT / "experiments"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoder", choices=["human", "length", "geometry", "external"], default="length")
    parser.add_argument("--seed", type=int, choices=[7, 17, 27], default=7)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        source, target = data["source_m"], data["target_rest_m"]
    if args.decoder == "external":
        if args.seed != 7:
            parser.error("The published external decoder uses seed 7.")
        sys.path.insert(0, str(EXPERIMENTS / "zero_shot_frontend_20261210"))
        from inference import ZeroShotDecoder
        prediction = ZeroShotDecoder().geometry(source, target)
    else:
        sys.path.insert(0, str(EXPERIMENTS / "multi_robot_condition_training_20261030"))
        from infer import prepare_inputs
        from train_compare import infer, restore
        source, target, single = prepare_inputs(source, target)
        if args.decoder == "human":
            from common import features, lengths
            from train import load_net, predict
            model, normalization = load_net(ROOT / "checkpoints/human" / f"D_seed{args.seed}.npz")
            prediction = predict(model, normalization, features(source, lengths(target)))
        else:
            model = restore(CHECKPOINTS / f"seed{args.seed}" / f"{args.decoder}_best.npz", args.decoder)
            prediction = infer(model, source, target, args.decoder)
        if single:
            prediction = prediction[0]
    with args.output.open("xb") as output:
        np.savez_compressed(output, prediction_m=prediction)
    print(f"Saved {prediction.shape} joint-origin coordinates in metres to {args.output}")


if __name__ == "__main__":
    main()
