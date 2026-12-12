#!/usr/bin/env python3
"""Check installed dependencies and shipped assets without modifying experiments."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares

from mapping_utils import load_mano
from train_shared_human_motion import MLP, directions, make_features
from verify_shared_motion_assets import predict

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_core():
    import matplotlib
    from matplotlib import pyplot as plt
    from PIL import Image
    import trimesh
    import yaml

    fig = plt.figure()
    fig.add_subplot(111, projection="3d").plot([0, 1], [0, 1], [0, 1])
    fig.canvas.draw()
    plt.close(fig)
    assert yaml.safe_load("enabled: true")["enabled"]
    assert Image.new("RGB", (4, 4)).size == (4, 4)
    assert trimesh.load(ROOT / "left/meshes/hand_base_link.STL").vertices.size

    manifest = json.loads((ROOT / "data/asset_manifest.json").read_text())
    for item in manifest["retained_assets"]:
        path = ROOT / item["path"]
        if sha(path) != item["sha256"]:
            raise RuntimeError(f"Retained asset checksum mismatch: {path}")
    reports = json.loads((ROOT / "experiments/report_sync_manifest.json").read_text())
    for rel, expected in reports["sha256"].items():
        if sha(ROOT / rel) != expected:
            raise RuntimeError(f"Report checksum mismatch: {rel}")

    data = np.load(ROOT / "artifacts/interhand_unified_human_to_custom_mano.npz", allow_pickle=True)
    assert len(data["human_joints"]) == 8247
    assert len(np.unique(data["subject_id"])) == 10
    assert load_mano(ROOT / "mano_v1_2/models/MANO_LEFT.pkl")["template_joints"].shape == (16, 3)
    target = np.load(ROOT / "artifacts/custom_mano_left_skeleton.npz")
    rest, edges = target["joint_positions"], target["edges"]
    lengths_mm = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1) * 1000
    fixed = np.load(ROOT / "artifacts/raw_skeleton_shared_to_custom.npz")
    x = make_features(fixed["q_c"], np.broadcast_to(lengths_mm, (8247, 15)))
    decoded = predict(fixed, x).reshape(-1, 16, 3)
    np.testing.assert_allclose(decoded, fixed["network_custom"], rtol=1e-10, atol=1e-9)
    report = json.loads((ROOT / "artifacts/raw_skeleton_shared_to_custom.json").read_text())
    unseen = np.isin(data["subject_id"].astype(str), report["unseen_subjects"])
    assert not set(report["train_subjects"]) & set(report["unseen_subjects"])
    rmse = float(np.sqrt(np.mean((decoded[unseen] - fixed["teacher_custom"][unseen]) ** 2)))
    np.testing.assert_allclose(rmse, report["metrics"]["unseen_subject"]["network_joint_rmse_mm"], atol=1e-10)
    shared = np.load(ROOT / "artifacts/shared_human_motion.npz")
    example_lengths = np.linalg.norm(shared["target"][edges[:, 1]] - shared["target"][edges[:, 0]], axis=1)
    example = predict(shared, make_features(directions(shared["source"][None]), example_lengths[None]))
    np.testing.assert_allclose(example.reshape(16, 3), shared["network"], rtol=1e-8, atol=1e-7)

    urdf = ROOT / "left/linkerhand_l20_left.urdf"
    meshes = list(ET.parse(urdf).getroot().iter("mesh"))
    for mesh in meshes:
        name = mesh.attrib["filename"]
        if name.startswith("package://"):
            name = name.split("/", 3)[-1]
        assert (urdf.parent / name).is_file()
    rng = np.random.default_rng(7)
    net = MLP(60, 128, 48, 7)
    net.step(rng.normal(size=(16, 60)), rng.normal(size=(16, 48)), {"step": 0})
    assert np.isfinite(net.predict(np.zeros((1, 60)))).all()
    solution = least_squares(lambda x: x - 0.5, [0.2], bounds=(0, 1))
    np.testing.assert_allclose(solution.x, [0.5], atol=1e-6)
    return {"retained_assets_verified": len(manifest["retained_assets"]),
            "report_assets_verified": len(reports["sha256"]), "samples": 8247,
            "subjects": 10, "urdf_mesh_references": len(meshes),
            "saved_weights_reproduce_outputs": True, "mlp_update_and_scipy_solver": "passed",
            "unseen_teacher_coordinate_rmse_mm": rmse}


def check_baselines():
    import nlopt
    import pinocchio as pin
    import torch
    import pytorch_lightning
    import smplx
    from dex_retargeting.optimizer import VectorOptimizer
    from dex_retargeting.seq_retarget import SeqRetargeting
    from model.tbs.tbs_net import TBSNet
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
    from trimesh.ray.ray_pyembree import RayMeshIntersector

    angles = torch.tensor([[0.1, 0.2, -0.1]])
    torch.testing.assert_close(matrix_to_axis_angle(axis_angle_to_matrix(angles)), angles)
    model = pin.buildModelFromUrdf(str(ROOT / "left/linkerhand_l20_left.urdf"))
    data = model.createData()
    pin.forwardKinematics(model, data, pin.neutral(model))
    assert np.isfinite(data.oMi[-1].translation).all()
    opt = nlopt.opt(nlopt.LD_SLSQP, 1)

    def objective(x, grad):
        if grad.size:
            grad[:] = 2 * (x - 0.5)
        return float(np.sum((x - 0.5) ** 2))

    opt.set_min_objective(objective)
    opt.set_lower_bounds([0.0])
    opt.set_upper_bounds([1.0])
    opt.set_xtol_rel(1e-8)
    np.testing.assert_allclose(opt.optimize([0.2]), [0.5], atol=1e-6)
    return {"versions": {p: importlib.metadata.version(p) for p in
                         ["torch", "pytorch-lightning", "torchmetrics", "nlopt", "pin", "eigenpy"]},
            "official_vector_and_s2h_imports": "passed", "pytorch3d_transforms": "passed",
            "pinocchio_fk": "passed", "nlopt_slsqp": "passed",
            "full_experiment_reproduced": False,
            "note": "Compatibility solver versions; trained weights and frozen data are separate prerequisites."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--require-raw-data", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"status": "passed", "python": platform.python_version(), "executable": sys.executable,
              "versions": {p: importlib.metadata.version(p) for p in
                           ["numpy", "scipy", "matplotlib", "Pillow", "PyYAML", "trimesh"]},
              "core": check_core()}
    manifest = json.loads((ROOT / "data/asset_manifest.json").read_text())
    missing = []
    for item in manifest["local_raw_data"]:
        path = ROOT / item["path"]
        if not path.is_file():
            missing.append(item["path"])
        else:
            assert path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], str(path)
    result["missing_raw_data"] = missing
    result["missing_full_experiment_inputs"] = [rel for rel in
        ["work/expansion/data.npz", "work/unseen_morphology_baselines_20261028/assets",
         "work/multi_robot_condition_training_20261030/seed7/geometry_best.npz"]
        if not (ROOT / rel).exists()]
    if args.baselines:
        result["baselines"] = check_baselines()
    if missing or result["missing_full_experiment_inputs"]:
        result["status"] = "environment_passed_experiment_assets_missing"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.require_raw_data and missing:
        raise SystemExit("Environment checks passed, but the required original annotations are missing.")


if __name__ == "__main__":
    main()
