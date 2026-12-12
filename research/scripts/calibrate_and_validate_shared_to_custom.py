#!/usr/bin/env python3
"""Calibrate raw InterHand skeletons and validate q_c -> Custom MANO.

This experiment deliberately uses the raw 3-D skeleton stored in the unified
dataset.  A wrist-centered palm frame removes per-frame world orientation;
normalized bone directions form q_c, and a small decoder reconstructs the
fixed Custom MANO target skeleton.  Existing MANO/Custom-MANO results are not
overwritten.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mapping_utils import target_parents, target_positions_from_directions
from train_shared_human_motion import MLP, directions, make_features, positions_from_directions, rmse_mm


def calibrate_frame(joints):
    joints = np.asarray(joints, dtype=float)
    root = joints[0]
    centered = joints - root
    # Forward points from wrist into the finger fan; side spans index to pinky.
    forward = centered[[1, 4, 7, 10]].mean(axis=0)
    forward /= max(np.linalg.norm(forward), 1e-8)
    side = centered[7] - centered[1]
    side -= np.dot(side, forward) * forward
    side /= max(np.linalg.norm(side), 1e-8)
    normal = np.cross(forward, side)
    normal /= max(np.linalg.norm(normal), 1e-8)
    side = np.cross(normal, forward)
    side /= max(np.linalg.norm(side), 1e-8)
    basis = np.stack([forward, side, normal], axis=1)
    canonical = centered @ basis
    return canonical, basis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/interhand_unified_human_to_custom_mano.npz")
    parser.add_argument("--target", default="artifacts/custom_mano_left_skeleton.npz")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="artifacts/raw_skeleton_shared_to_custom")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    data = np.load(args.data, allow_pickle=True)
    target = np.load(args.target, allow_pickle=True)
    target_rest = np.asarray(target["joint_positions"], dtype=float)
    parents = target_parents(target["edges"])
    subjects = np.asarray(data["subject_id"]).astype(str)
    unique_subjects = np.array(sorted(np.unique(subjects)))
    test_subjects = unique_subjects[:: max(1, len(unique_subjects) // 2)][-2:]
    train_subjects = np.array([s for s in unique_subjects if s not in set(test_subjects)])
    train_mask = np.isin(subjects, train_subjects)

    canonical = np.zeros_like(data["human_joints"], dtype=float)
    bases = np.zeros((len(canonical), 3, 3), dtype=float)
    for i, joints in enumerate(data["human_joints"]):
        canonical[i], bases[i] = calibrate_frame(joints)
    q_c = directions(canonical)
    unit_error = np.abs(np.linalg.norm(q_c, axis=-1) - 1.0)
    orth_error = np.linalg.norm(np.matmul(bases.transpose(0, 2, 1), bases) - np.eye(3), axis=(1, 2))
    # Fixed target morphology is expressed in millimetres for the decoder.
    target_lengths_mm = np.linalg.norm(target_rest[target["edges"][:, 1]] - target_rest[target["edges"][:, 0]], axis=1)[None] * 1000.0
    target_lengths_mm = np.repeat(target_lengths_mm, len(q_c), axis=0)
    teacher = np.stack([
        target_positions_from_directions(positions_from_directions(q), target_rest, parents)
        for q in q_c
    ])
    teacher -= teacher[:, :1]
    teacher_mm = teacher * 1000.0
    x = make_features(q_c, target_lengths_mm)
    y = teacher_mm.reshape(len(x), -1)
    train_indices = np.flatnonzero(train_mask)
    x_mean, x_std = x[train_indices].mean(0), x[train_indices].std(0)
    x_std[x_std < 1e-8] = 1.0
    y_mean, y_std = y[train_indices].mean(0), y[train_indices].std(0)
    y_std[y_std < 1e-8] = 1.0
    x_norm = (x - x_mean) / x_std
    y_norm = (y - y_mean) / y_std
    net = MLP(x.shape[1], args.hidden, y.shape[1], args.seed)
    state = {"step": 0}
    losses = []
    for _ in range(args.epochs):
        order = rng.permutation(train_indices)
        batch_losses = []
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            batch_losses.append(net.step(x_norm[batch], y_norm[batch], state))
        losses.append(float(np.mean(batch_losses)))

    pred = (net.predict(x_norm) * y_std + y_mean).reshape(-1, 16, 3)
    direct = teacher_mm
    tip_ids = [3, 6, 9, 12, 15]
    metrics = {}
    for name, mask in [("seen_subject", train_mask), ("unseen_subject", ~train_mask)]:
        metrics[name] = {
            "samples": int(mask.sum()),
            "network_joint_rmse_mm": rmse_mm(pred[mask], teacher_mm[mask]),
            "direct_geometry_teacher_rmse_mm": rmse_mm(direct[mask], teacher_mm[mask]),
            "network_tip_rmse_mm": rmse_mm(pred[mask][:, tip_ids], teacher_mm[mask][:, tip_ids]),
            "direct_geometry_teacher_tip_rmse_mm": rmse_mm(direct[mask][:, tip_ids], teacher_mm[mask][:, tip_ids]),
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), canonical_joints=canonical, q_c=q_c, basis=bases, teacher_custom=teacher_mm, network_custom=pred, w1=net.w1, b1=net.b1, w2=net.w2, b2=net.b2, w3=net.w3, b3=net.b3, input_mean=x_mean, input_std=x_std, output_mean=y_mean, output_std=y_std)
    report = {
        "data": args.data,
        "samples": int(len(q_c)),
        "train_subjects": train_subjects.tolist(),
        "unseen_subjects": test_subjects.tolist(),
        "calibration": {
            "frame": "wrist-centered orthonormal palm frame from wrist, index/middle/ring/pinky MCP anchors",
            "mean_direction_unit_error": float(unit_error.mean()),
            "max_direction_unit_error": float(unit_error.max()),
            "mean_frame_orthogonality_error": float(orth_error.mean()),
            "max_frame_orthogonality_error": float(orth_error.max()),
        },
        "shared_representation": "q_c = 15 normalized bone directions in the calibrated hand frame",
        "metrics": metrics,
        "note": "The direct geometry teacher is exact by construction; this experiment validates the raw-skeleton calibration and q_c -> fixed Custom MANO decoder interface, while retaining earlier MANO and residual-MLP artifacts.",
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Raw skeleton calibration and q_c to Custom MANO", "", f"train subjects: {', '.join(train_subjects)}", f"unseen subjects: {', '.join(test_subjects)}", f"mean direction unit error: {unit_error.mean():.3e}", f"mean frame orthogonality error: {orth_error.mean():.3e}", "", "| split | samples | network joint RMSE (mm) | network tip RMSE (mm) |", "|---|---:|---:|---:|"]
    for name, value in metrics.items():
        lines.append(f"| {name} | {value['samples']} | {value['network_joint_rmse_mm']:.3f} | {value['network_tip_rmse_mm']:.3f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
