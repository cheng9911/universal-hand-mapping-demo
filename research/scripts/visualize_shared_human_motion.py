#!/usr/bin/env python3
"""Render the held-out human-to-human shared-motion example."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np

EDGES = np.array([
    [0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [5, 6],
    [0, 7], [7, 8], [8, 9], [0, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15],
])


def draw(draw_context, joints, title, color, origin, scale):
    joints = np.asarray(joints)
    # Oblique orthographic projection, with depth encoded by a small offset.
    xy = joints[:, :2] + 0.35 * joints[:, 2:3] * np.array([1.0, -1.0])
    points = [(int(origin[0] + p[0] * scale), int(origin[1] - p[1] * scale)) for p in xy]
    draw_context.text((origin[0] - 150, origin[1] - 220), title, fill="black")
    for parent, child in EDGES:
        draw_context.line([points[parent], points[child]], fill=color, width=3)
    for point in points:
        draw_context.ellipse((point[0] - 4, point[1] - 4, point[0] + 4, point[1] + 4), fill=color)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="artifacts/shared_human_motion.npz")
    parser.add_argument("--output", default="artifacts/visuals_shared_motion/shared_human_motion_example.png")
    args = parser.parse_args()
    data = np.load(args.input)
    canvas = Image.new("RGB", (1400, 1000), "white")
    painter = ImageDraw.Draw(canvas)
    panels = [("source", "Source human motion", "#1f77b4"),
              ("target", "Ground-truth target morphology", "#2ca02c"),
              ("network", "Shared-space network", "#d62728"),
              ("direct", "Direct direction baseline", "#9467bd")]
    for index, (key, title, color) in enumerate(panels):
        row, col = divmod(index, 2)
        joints = np.asarray(data[key])
        extent = max(np.ptp(joints[:, 0]), np.ptp(joints[:, 1]), np.ptp(joints[:, 2]), 1.0)
        draw(draw_context=painter, joints=joints, title=title, color=color,
             origin=(350 + col * 700, 280 + row * 500), scale=300.0 / extent)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(output)


if __name__ == "__main__":
    main()
