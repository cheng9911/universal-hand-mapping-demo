"""Create a camera pinch reference from a user-confirmed contact snapshot. No CAN."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .fingertips import FINGERS, TIP_IDS
from .pinch_reference import PinchReference


def make_reference(snapshot, finger, base=None, source="webcam", landmark_space="world", camera=0,
                   input_mirrored=False):
    snapshot = Path(snapshot)
    data = json.loads(snapshot.read_text())
    frame = data["frame"]
    points = np.asarray(frame["observed21_m"], dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("Contact snapshot needs 21 finite observed points")
    if finger not in FINGERS[:4]:
        raise ValueError("Unknown contact finger")
    width = float(np.linalg.norm(points[5] - points[17]))
    gap = float(np.linalg.norm(points[TIP_IDS[FINGERS.index(finger)]] - points[4]))
    if not .015 < width < .25 or not 0 <= gap / width <= 1:
        raise ValueError("Contact observation is implausible; inspect tracking before using it as a reference")
    for key, value in (("source", source), ("landmark_space", landmark_space)):
        if key in frame and frame[key] != value:
            raise ValueError(f"Snapshot {key} differs from requested reference")
    if base is not None:
        reference = PinchReference(base)
        reference.validate_source(source, landmark_space, camera, input_mirrored)
        config = reference.config
    else:
        config = {"version": 1, "basis": "observed_tip_gap_over_palm_width", "source": source,
                  "landmark_space": landmark_space, "camera": camera, "input_mirrored": input_mirrored,
                  "scope": "camera contact-distance reference; not robot angle calibration or measured physical accuracy",
                  "fingers": {}}
    config["fingers"][finger] = {"contact_confirmed": True, "closed_ratio": gap / width,
                                "observed_closed_gap_m": gap, "observed_palm_width_m": width,
                                "snapshot": str(snapshot.resolve()),
                                "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                                "status": "single_observation_reference_needs_live_validation"}
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--finger", choices=FINGERS[:4], required=True)
    parser.add_argument("--confirm-contact", action="store_true", required=True,
                        help="Confirm your own thumb and selected finger were actually touching in this snapshot")
    parser.add_argument("--base", type=Path, help="Merge another explicitly confirmed finger into an existing reference")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; never overwrite a reference")
    parser.add_argument("--source", choices=["webcam", "realsense"], default="webcam")
    parser.add_argument("--landmark-space", choices=["world", "depth"], default="world")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--input-mirrored", action="store_true")
    args = parser.parse_args(argv)
    config = make_reference(args.snapshot, args.finger, args.base, args.source, args.landmark_space,
                            args.camera, args.input_mirrored)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    PinchReference(args.output)
    print(f"Camera pinch reference: {args.output}; fingers={', '.join(config['fingers'])}; needs live validation")


if __name__ == "__main__":
    main()
