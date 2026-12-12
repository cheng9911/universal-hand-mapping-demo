#!/usr/bin/env python3
"""Render the four left-hand URDFs at feasible, open poses (NumPy, trimesh, Matplotlib)."""

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "experiments/shared_motion_expansion"))
sys.path.insert(0, str(ROOT / "experiments/cross_robot_custom_20261030"))
from urdf_geometry import fk, parse_urdf, transform, vec
from urdf_model import Model

DEX_HANDS = WORKSPACE / "Anytelelop/dex-retargeting/assets/robots/hands"
MODELS = (
    ("linkerhand", "LinkerHand", ROOT / "left/linkerhand_l20_left.urdf"),
    ("inspire", "Inspire", DEX_HANDS / "inspire_hand/inspire_hand_left.urdf"),
    ("ability", "Ability", DEX_HANDS / "ability_hand/ability_hand_left.urdf"),
    ("svh", "SCHUNK SVH", DEX_HANDS / "schunk_hand/schunk_svh_hand_left.urdf"),
)


def load_visuals(urdf, link_poses):
    """Apply each URDF visual's scale and origin, then the link pose."""
    chunks = []
    for link in ET.parse(urdf).getroot().findall("link"):
        for visual in link.findall("visual"):
            mesh_node = visual.find("geometry/mesh")
            if mesh_node is None:
                raise ValueError(f"Unexpected non-mesh visual in {urdf}: {link.attrib['name']}")
            mesh_path = urdf.parent / mesh_node.attrib["filename"]
            mesh = trimesh.load(mesh_path, force="scene", process=False).to_geometry()
            origin = visual.find("origin")
            pose = link_poses[link.attrib["name"]] @ transform(vec(origin, "xyz"), vec(origin, "rpy"))
            vertices = mesh.vertices * vec(mesh_node, "scale", "1 1 1")
            vertices = trimesh.transform_points(vertices, pose)
            chunks.append(vertices[mesh.faces])
    if not chunks:
        raise ValueError(f"No visual meshes in {urdf}")
    return np.concatenate(chunks)


def normalize(v):
    return v / np.linalg.norm(v)


def render(urdf, path, size):
    model = Model(urdf)
    pose = model.zero.copy()
    spread_joint = "left_hand_Finger_Spread"
    if spread_joint in model.active:
        spread = model.active.index(spread_joint)
        pose[spread] = model.lo[spread]
    _, full = model.forward(pose)
    if np.any(full < model.full_lo - 1e-9) or np.any(full > model.full_hi + 1e-9):
        raise ValueError(f"Open pose outside joint limits: {urdf}")

    _, joints, root = parse_urdf(urdf)
    _, links = fk(joints, root, full)
    triangles = load_visuals(urdf, links)
    # For these four URDFs the fingers extend along +Z and flex toward +X.
    # Look from +X with +Z up so the palms face the viewer and wrists stay level.
    projected = triangles[..., [1, 2, 0]]
    normal = np.cross(projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0])
    norm = np.linalg.norm(normal, axis=1)
    keep = norm > 1e-16
    projected = projected[keep]
    normal = normal[keep] / norm[keep, None]
    # STL, OBJ and GLB assets share a neutral finish under the same studio light.
    intensity = 0.40 + 0.56 * np.abs(normal @ normalize(np.array([-0.42, 0.35, 0.84])))
    tint = intensity[:, None] * np.array([0.78, 0.83, 0.89])
    order = np.argsort(projected[:, :, 2].mean(axis=1))
    xy = projected[:, :, :2]
    low, high = xy.min(axis=(0, 1)), xy.max(axis=(0, 1))
    side = (high - low).max() / 0.90
    center_x = (low[0] + high[0]) / 2
    bottom = low[1] - 0.05 * side
    figure = Figure(figsize=(size / 100, size / 100), dpi=100)
    FigureCanvasAgg(figure)
    axes = figure.add_axes([0, 0, 1, 1], aspect="equal")
    axes.set_axis_off()
    axes.set_xlim(center_x - side / 2, center_x + side / 2)
    axes.set_ylim(bottom, bottom + side)
    axes.add_collection(PolyCollection(xy[order], facecolors=tint[order], edgecolors="face",
                                      linewidths=0.16))
    figure.savefig(path, transparent=True)
    print(f"{path.name}: {len(model.active)} independent actuators, {len(triangles)} visual triangles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work/urdf_palm_gallery")
    parser.add_argument("--size", type=int, default=500, help="Square image size in pixels")
    args = parser.parse_args()
    if args.size < 128:
        parser.error("--size must be at least 128")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gallery = Image.new("RGB", (args.size * len(MODELS), args.size + 38), "white")
    draw = ImageDraw.Draw(gallery)
    for i, (stem, name, urdf) in enumerate(MODELS):
        target = args.out_dir / f"{stem}.png"
        render(urdf, target, args.size)
        with Image.open(target) as hand:
            gallery.paste(hand, (i * args.size, 0), hand.getchannel("A"))
        draw.text(((i + 0.5) * args.size, args.size + 14), name, fill="#142738", anchor="mm")
    gallery.save(args.out_dir / "gallery.png")


if __name__ == "__main__":
    main()
