#!/usr/bin/env python3
"""Build a left-hand URDF/MANO inspection report for the first experiment stage."""

from __future__ import annotations

import argparse
import json
import math
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def rpy_matrix(rpy):
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def transform(xyz, rpy):
    t = np.eye(4)
    t[:3, :3] = rpy_matrix(rpy)
    t[:3, 3] = xyz
    return t


def parse_vec(node, key, default):
    raw = node.attrib.get(key, default)
    return np.array([float(x) for x in raw.split()], dtype=float)


def parse_urdf(path):
    root = ET.parse(path).getroot()
    links = {x.attrib["name"] for x in root.findall("link")}
    joints = {}
    children = set()
    mimic = []
    for node in root.findall("joint"):
        name = node.attrib["name"]
        parent = node.find("parent").attrib["link"]
        child = node.find("child").attrib["link"]
        origin = node.find("origin")
        xyz = parse_vec(origin, "xyz", "0 0 0") if origin is not None else np.zeros(3)
        rpy = parse_vec(origin, "rpy", "0 0 0") if origin is not None else np.zeros(3)
        axis_node = node.find("axis")
        axis = parse_vec(axis_node, "xyz", "1 0 0") if axis_node is not None else np.array([1., 0., 0.])
        limit_node = node.find("limit")
        limit = None
        if limit_node is not None:
            limit = {k: float(v) for k, v in limit_node.attrib.items() if k in {"lower", "upper", "effort", "velocity"}}
        joints[name] = {
            "name": name,
            "type": node.attrib.get("type", "fixed"),
            "parent": parent,
            "child": child,
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis / np.linalg.norm(axis),
            "limit": limit,
        }
        children.add(child)
        m = node.find("mimic")
        if m is not None:
            mimic.append({
                "joint": name,
                "driver": m.attrib["joint"],
                "multiplier": float(m.attrib.get("multiplier", 1.0)),
                "offset": float(m.attrib.get("offset", 0.0)),
            })
    roots = sorted(links - children)
    return links, joints, mimic, roots


def fk_zero(joints, root_link):
    by_parent = {}
    for j in joints.values():
        by_parent.setdefault(j["parent"], []).append(j)
    link_tf = {root_link: np.eye(4)}
    joint_tf = {}
    queue = [root_link]
    while queue:
        parent = queue.pop(0)
        for j in by_parent.get(parent, []):
            jt = link_tf[parent] @ transform(j["xyz"], j["rpy"])
            joint_tf[j["name"]] = jt
            link_tf[j["child"]] = jt
            queue.append(j["child"])
    return link_tf, joint_tf


class _ChumpyShim:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class _ManoUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("chumpy.ch", "Ch"), ("chumpy.reordering", "Select")}:
            return _ChumpyShim
        return super().find_class(module, name)


def load_mano_summary(path):
    with open(path, "rb") as f:
        data = _ManoUnpickler(f, encoding="latin1").load()
    out = {"path": str(path), "keys": sorted(data.keys())}
    for key in ["v_template", "posedirs", "weights", "hands_components", "f", "J_regressor", "kintree_table"]:
        if key not in data:
            continue
        value = data[key]
        shape = list(value.shape) if hasattr(value, "shape") else None
        out[key] = {"type": type(value).__name__, "shape": shape}
    out["joint_count"] = int(data["J_regressor"].shape[0])
    out["vertex_count"] = int(data["v_template"].shape[0])
    out["face_count"] = int(data["f"].shape[0])
    return out


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", default="left/linkerhand_l20_left.urdf")
    ap.add_argument("--mano", default="mano_v1_2/models/MANO_LEFT.pkl")
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()
    urdf = Path(args.urdf)
    mano = Path(args.mano)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    links, joints, mimic, roots = parse_urdf(urdf)
    root = "hand_base_link" if "hand_base_link" in links else roots[0]
    link_tf, joint_tf = fk_zero(joints, root)
    joint_report = {}
    for name, j in joints.items():
        tf = joint_tf[name]
        joint_report[name] = {
            "parent": j["parent"],
            "child": j["child"],
            "type": j["type"],
            "origin_xyz": j["xyz"].tolist(),
            "origin_rpy": j["rpy"].tolist(),
            "axis_local": j["axis"].tolist(),
            "position_world_at_zero": tf[:3, 3].tolist(),
            "axis_world_at_zero": (tf[:3, :3] @ j["axis"]).tolist(),
            "limit": j["limit"],
        }
    report = {
        "urdf": str(urdf),
        "mano": str(mano),
        "side": "left",
        "root_link": root,
        "length_unit": "meter (validated against URDF-scale geometry; STL has no embedded unit metadata)",
        "link_count": len(links),
        "joint_count": len(joints),
        "independent_joint_count": len(joints) - len(mimic),
        "mimic_constraints": mimic,
        "roots": roots,
        "joints": jsonable(joint_report),
        "mano_summary": load_mano_summary(mano),
    }
    target = out / "left_urdf_fk_report.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {target}")
    print(f"links={len(links)} joints={len(joints)} independent={len(joints)-len(mimic)} mimic={len(mimic)}")
    print(f"mano joints={report['mano_summary']['joint_count']} vertices={report['mano_summary']['vertex_count']} faces={report['mano_summary']['face_count']}")


if __name__ == "__main__":
    main()
