"""Explicitly confirmed camera contact references, separate from joint calibration."""
import json
from pathlib import Path

import numpy as np

from .fingertips import FINGERS


class PinchReference:
    def __init__(self, filename):
        self.filename = Path(filename)
        self.config = json.loads(self.filename.read_text())
        cfg = self.config
        if cfg.get("version") != 1 or cfg.get("basis") != "observed_tip_gap_over_palm_width":
            raise ValueError("Unsupported camera pinch reference")
        if cfg.get("source") not in ("webcam", "realsense") or cfg.get("landmark_space") not in ("world", "depth"):
            raise ValueError("Camera pinch reference needs its source and landmark space")
        self.radii = np.zeros(4)
        self.calibrated = np.zeros(4, dtype=bool)
        fingers = cfg.get("fingers", {})
        if not fingers or any(name not in FINGERS[:4] for name in fingers):
            raise ValueError("Camera pinch reference needs known finger names")
        for name, data in fingers.items():
            radius = data.get("closed_ratio")
            if (data.get("contact_confirmed") is not True or not isinstance(radius, (int, float)) or
                    not np.isfinite(radius) or not 0 <= radius <= 1):
                raise ValueError("Pinch references require confirmed contact and a finite radius within 0..1 palm widths")
            i = FINGERS.index(name)
            self.radii[i] = radius
            self.calibrated[i] = True

    def validate_source(self, source, landmark_space, camera=0, input_mirrored=False):
        expected = {"source": source, "landmark_space": landmark_space, "input_mirrored": input_mirrored}
        if source == "webcam":
            expected["camera"] = camera
        for key, value in expected.items():
            if self.config.get(key) != value:
                raise ValueError(f"Camera pinch reference {key} differs; capture new contact samples for this camera setup")

    def adjust_vectors(self, raw_vectors_m, palm_width_m):
        """Monotone distance remap; only explicitly sampled fingers are changed.

        The observed closed distance becomes zero. Greater distances retain
        their direction and increase continuously. Raw observations stay in the
        diagnostic record. This does not fit robot gains, zeros or pad geometry.
        """
        vectors = np.asarray(raw_vectors_m, dtype=float)
        ratio = np.linalg.norm(vectors, axis=1) / palm_width_m
        adjusted = np.maximum(0, ratio - self.radii)
        scale = np.divide(adjusted, ratio, out=np.ones_like(ratio), where=ratio > 1e-12)
        return vectors * scale[:, None], adjusted
