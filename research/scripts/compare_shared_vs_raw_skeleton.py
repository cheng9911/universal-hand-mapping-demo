#!/usr/bin/env python3
"""Fair real-skeleton comparison: shared q_c versus raw calibrated joints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from calibrate_and_validate_shared_to_custom import calibrate_frame
from mapping_utils import target_parents, target_positions_from_directions
from train_shared_human_motion import MLP, directions, make_features, positions_from_directions, rmse_mm


def train_model(features, targets, train_indices, epochs, hidden, batch_size, seed):
    x_mean, x_std = features[train_indices].mean(0), features[train_indices].std(0)
    x_std[x_std < 1e-8] = 1.0
    y = targets.reshape(len(targets), -1)
    y_mean, y_std = y[train_indices].mean(0), y[train_indices].std(0)
    y_std[y_std < 1e-8] = 1.0
    x_norm = (features - x_mean) / x_std
    y_norm = (y - y_mean) / y_std
    model = MLP(x_norm.shape[1], hidden, y_norm.shape[1], seed)
    state = {"step": 0}
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(train_indices)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            model.step(x_norm[batch], y_norm[batch], state)
    pred = (model.predict(x_norm) * y_std + y_mean).reshape(-1, 16, 3)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/interhand_unified_human_to_custom_mano.npz")
    parser.add_argument("--target", default="artifacts/custom_mano_left_skeleton.npz")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="artifacts/shared_vs_raw_skeleton")
    args = parser.parse_args()
    data = np.load(args.data, allow_pickle=True)
    target_data = np.load(args.target, allow_pickle=True)
    target_rest = np.asarray(target_data["joint_positions"], dtype=float)
    parents = target_parents(target_data["edges"])
    subjects = np.asarray(data["subject_id"]).astype(str)
    unique_subjects = np.array(sorted(np.unique(subjects)))
    test_subjects = unique_subjects[:: max(1, len(unique_subjects) // 2)][-2:]
    train_subjects = np.array([s for s in unique_subjects if s not in set(test_subjects)])
    train_mask = np.isin(subjects, train_subjects)
    train_indices = np.flatnonzero(train_mask)

    canonical = np.stack([calibrate_frame(joints)[0] for joints in data["human_joints"]])
    q_c = directions(canonical)
    canonical_positions = np.stack([positions_from_directions(q) for q in q_c])
    teacher = np.stack([target_positions_from_directions(cp, target_rest, parents) for cp in canonical_positions])
    teacher -= teacher[:, :1]
    target_mm = teacher * 1000.0
    target_lengths_mm = np.linalg.norm(target_rest[target_data["edges"][:, 1]] - target_rest[target_data["edges"][:, 0]], axis=1)[None] * 1000.0
    target_lengths_mm = np.repeat(target_lengths_mm, len(q_c), axis=0)
    shared_x = make_features(q_c, target_lengths_mm)
    raw_x = np.concatenate([canonical.reshape(len(canonical), -1) * 1000.0, target_lengths_mm], axis=1)
    shared_pred = train_model(shared_x, target_mm, train_indices, args.epochs, args.hidden, args.batch_size, args.seed)
    raw_pred = train_model(raw_x, target_mm, train_indices, args.epochs, args.hidden, args.batch_size, args.seed)
    tip_ids = [3, 6, 9, 12, 15]
    metrics = {}
    for name, mask in [("seen_subject", train_mask), ("unseen_subject", ~train_mask)]:
        metrics[name] = {
            "samples": int(mask.sum()),
            "shared_qc_joint_rmse_mm": rmse_mm(shared_pred[mask], target_mm[mask]),
            "raw_joint_mlp_joint_rmse_mm": rmse_mm(raw_pred[mask], target_mm[mask]),
            "shared_qc_tip_rmse_mm": rmse_mm(shared_pred[mask][:, tip_ids], target_mm[mask][:, tip_ids]),
            "raw_joint_mlp_tip_rmse_mm": rmse_mm(raw_pred[mask][:, tip_ids], target_mm[mask][:, tip_ids]),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "data": args.data,
        "samples": int(len(q_c)),
        "train_subjects": train_subjects.tolist(),
        "unseen_subjects": test_subjects.tolist(),
        "protocol": "same raw skeletons, same wrist/palm calibration, same Custom MANO teacher, same subject split and MLP capacity",
        "metrics": metrics,
        "interpretation": "This is an apples-to-apples representation comparison. The teacher is generated from the calibrated skeleton q_c, so it measures decoder/representation behavior rather than independent visual ground-truth accuracy.",
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Shared q_c versus raw calibrated skeleton MLP", "", f"train subjects: {', '.join(train_subjects)}", f"unseen subjects: {', '.join(test_subjects)}", "", "| split | shared q_c joint | raw-joint MLP joint | shared q_c tip | raw-joint MLP tip |", "|---|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['shared_qc_joint_rmse_mm']:.3f} | {m['raw_joint_mlp_joint_rmse_mm']:.3f} | {m['shared_qc_tip_rmse_mm']:.3f} | {m['raw_joint_mlp_tip_rmse_mm']:.3f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    np.savez_compressed(out.with_suffix(".npz"), target=target_mm, shared_pred=shared_pred, raw_pred=raw_pred, q_c=q_c, canonical=canonical)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
