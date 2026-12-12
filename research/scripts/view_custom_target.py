#!/usr/bin/env python3
"""Display a recorded Custom decoder output and optionally save the window canvas."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from train_shared_human_motion import EDGES


def target_figure(points):
    figure = Figure(figsize=(5, 5), dpi=120, facecolor="#F7FBFD")
    axes = figure.add_axes([0.06, 0.06, 0.88, 0.88], aspect="equal")
    axes.set_axis_off()
    # In the recorded palm frame +X points along the fingers and +Y across the palm.
    x, y = -points[:, 1], points[:, 0]
    for parent, child in EDGES:
        axes.plot(x[[parent, child]], y[[parent, child]], color="#21678F",
                  linewidth=3.4, solid_capstyle="round")
    axes.scatter(x[1:], y[1:], s=45, facecolor="#F7FBFD",
                 edgecolor="#21678F", linewidth=1.6, zorder=3)
    axes.scatter(x[:1], y[:1], s=62, color="#21678F", zorder=3)
    axes.margins(0.08)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Runtime JSON with frame.decoded_m")
    parser.add_argument("--capture", type=Path, help="Save the displayed canvas as a PNG and close")
    args = parser.parse_args()

    frame = json.loads(args.snapshot.read_text(encoding="utf-8"))["frame"]
    points = np.asarray(frame.get("decoded_m"), dtype=float)
    if points.shape != (16, 3) or not np.isfinite(points).all():
        parser.error("snapshot must contain 16 finite Custom joint coordinates in frame.decoded_m")

    import tkinter as tk
    from PIL import Image

    window = tk.Tk()
    window.title("Custom target pose")
    canvas = FigureCanvasTkAgg(target_figure(points), master=window)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    canvas.draw()
    window.bind("<Escape>", lambda _: window.destroy())
    if args.capture is not None:
        window.wait_visibility()
        window.update_idletasks()
        canvas.draw()
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        # Save the actual Tk canvas backing buffer, without the desktop or title bar.
        rgba = np.asarray(canvas.buffer_rgba())
        Image.fromarray(rgba).save(args.capture)
        window.destroy()
    else:
        window.mainloop()


if __name__ == "__main__":
    main()
