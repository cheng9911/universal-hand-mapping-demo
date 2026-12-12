#!/usr/bin/env python3
"""Proof-of-concept for a morphology-conditioned shared human motion space.

The input is a source hand represented only by normalized bone directions.  A
target hand morphology (MANO beta or its 15 bone lengths) conditions a decoder
that reconstructs the same motion on the target morphology.  This deliberately
does not use the current Custom MANO teacher, so it tests whether the first
stage can be formulated as human-to-human motion transfer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mapping_utils import fk, load_mano, mano_rest_joints, target_positions_from_directions


EDGES = np.array([
    [0, 1], [1, 2], [2, 3],
    [0, 4], [4, 5], [5, 6],
    [0, 7], [7, 8], [8, 9],
    [0, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15],
], dtype=int)
PARENTS = np.full(16, -1, dtype=int)
PARENTS[0] = 0
PARENTS[EDGES[:, 1]] = EDGES[:, 0]


class MLP:
    def __init__(self, in_dim, hidden, out_dim, seed=7):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / in_dim), (in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, np.sqrt(2 / hidden), (hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.w3 = rng.normal(0, np.sqrt(2 / hidden), (hidden, out_dim))
        self.b3 = np.zeros(out_dim)

    def forward(self, x):
        h1 = np.tanh(x @ self.w1 + self.b1)
        h2 = np.tanh(h1 @ self.w2 + self.b2)
        return h2 @ self.w3 + self.b3, (x, h1, h2)

    def predict(self, x):
        return self.forward(x)[0]

    def step(self, x, y, state, lr=2e-3, weight_decay=1e-5):
        pred, (x, h1, h2) = self.forward(x)
        n = max(len(x), 1)
        dy = 2 * (pred - y) / n
        grads = {
            "w3": h2.T @ dy + weight_decay * self.w3,
            "b3": dy.sum(0),
            "w2": h1.T @ ((dy @ self.w3.T) * (1 - h2 * h2)) + weight_decay * self.w2,
            "b2": ((dy @ self.w3.T) * (1 - h2 * h2)).sum(0),
        }
        dh1 = ((dy @ self.w3.T) * (1 - h2 * h2)) @ self.w2.T
        grads["w1"] = x.T @ (dh1 * (1 - h1 * h1)) + weight_decay * self.w1
        grads["b1"] = (dh1 * (1 - h1 * h1)).sum(0)
        state["step"] += 1
        for name, grad in grads.items():
            state.setdefault("m_" + name, np.zeros_like(grad))
            state.setdefault("v_" + name, np.zeros_like(grad))
            state["m_" + name] = 0.9 * state["m_" + name] + 0.1 * grad
            state["v_" + name] = 0.999 * state["v_" + name] + 0.001 * grad * grad
            mhat = state["m_" + name] / (1 - 0.9 ** state["step"])
            vhat = state["v_" + name] / (1 - 0.999 ** state["step"])
            setattr(self, name, getattr(self, name) - lr * mhat / (np.sqrt(vhat) + 1e-8))
        return float(np.mean((pred - y) ** 2))


def directions(joints):
    bones = joints[:, EDGES[:, 1]] - joints[:, EDGES[:, 0]]
    lengths = np.linalg.norm(bones, axis=-1, keepdims=True)
    return bones / np.maximum(lengths, 1e-8)


def positions_from_directions(q_c):
    """Embed normalized bone directions in a unit-length canonical skeleton."""
    positions = np.zeros((16, 3), dtype=float)
    for edge_index, (parent, child) in enumerate(EDGES):
        positions[child] = positions[parent] + q_c[edge_index]
    return positions


def morphology_from_beta(model, beta):
    rest = mano_rest_joints(model, beta)
    lengths = np.linalg.norm(rest[EDGES[:, 1]] - rest[EDGES[:, 0]], axis=1)
    return rest, lengths


def make_features(q_c, target_lengths_mm):
    # q_c is the morphology-free motion representation; target lengths are
    # the only embodiment information supplied to the decoder.
    return np.concatenate([q_c.reshape(len(q_c), -1), target_lengths_mm], axis=1)


def target_pose(model, theta, target_rest):
    positions, _ = fk(target_rest, theta, model["parents"])
    return positions - positions[0]


def rmse_mm(pred_mm, target_mm):
    """RMSE for arrays already expressed in millimetres."""
    return float(np.sqrt(np.mean((pred_mm - target_mm) ** 2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="artifacts/interhand_unified_human_to_custom_mano.npz")
    parser.add_argument("--mano", default="mano_v1_2/models/MANO_LEFT.pkl")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="artifacts/shared_human_motion")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    data = np.load(args.data, allow_pickle=True)
    subjects = np.asarray(data["subject_id"]).astype(str)
    unique_subjects = np.array(sorted(np.unique(subjects)))
    if len(unique_subjects) < 4:
        raise ValueError("at least four subjects are required for a cross-morphology split")
    # Keep two subjects entirely out of source and target morphology training.
    test_subjects = unique_subjects[:: max(1, len(unique_subjects) // 2)][-2:]
    train_subjects = np.array([s for s in unique_subjects if s not in set(test_subjects)])
    source_train = np.isin(subjects, train_subjects)
    source_test = ~source_train
    model_data = load_mano(args.mano)
    subject_beta = {s: data["beta_h"][subjects == s].mean(0) for s in unique_subjects}
    subject_rest = {}
    subject_lengths = {}
    for s, beta in subject_beta.items():
        subject_rest[s], subject_lengths[s] = morphology_from_beta(model_data, beta)

    theta_all = np.asarray(data["theta_h"], dtype=float)
    # Use the released MANO fit consistently for this proof-of-concept.  The
    # InterHand 3-D joint annotation uses a dataset-specific index/frame
    # convention; mixing it with MANO theta here would measure annotation
    # alignment error instead of shared-motion feasibility.
    source_fk = np.stack([
        target_pose(model_data, theta, mano_rest_joints(model_data, beta))
        for theta, beta in zip(theta_all, data["beta_h"])
    ])
    q_c_all = directions(source_fk)
    # Each epoch pairs a source motion with a randomly selected target shape.
    # The held-out evaluation uses fixed source/target subject combinations.
    train_indices = np.flatnonzero(source_train)
    target_ids_train = rng.choice(train_subjects, size=len(train_indices), replace=True)
    target_lengths_train = np.stack([subject_lengths[s] for s in target_ids_train]) * 1000.0
    target_gt_train = np.stack([
        target_pose(model_data, theta_all[i], subject_rest[s]) * 1000.0
        for i, s in zip(train_indices, target_ids_train)
    ])
    x_train = make_features(q_c_all[train_indices], target_lengths_train)
    y_train = target_gt_train.reshape(len(train_indices), -1)
    x_mean, x_std = x_train.mean(0), x_train.std(0)
    x_std[x_std < 1e-8] = 1.0
    y_mean, y_std = y_train.mean(0), y_train.std(0)
    y_std[y_std < 1e-8] = 1.0
    x_norm = (x_train - x_mean) / x_std
    y_norm = (y_train - y_mean) / y_std
    net = MLP(x_norm.shape[1], args.hidden, y_norm.shape[1], args.seed)
    state = {"step": 0}
    losses = []
    for _ in range(args.epochs):
        order = rng.permutation(len(x_norm))
        batch_losses = []
        for start in range(0, len(order), args.batch_size):
            batch_losses.append(net.step(x_norm[order[start:start + args.batch_size]], y_norm[order[start:start + args.batch_size]], state))
        losses.append(float(np.mean(batch_losses)))

    # Build fixed cross-morphology evaluation pairs.
    eval_records = []
    for source_name, source_mask, target_names in [
        ("seen_source_to_seen_morphology", source_train, train_subjects),
        ("unseen_source_to_seen_morphology", source_test, train_subjects),
        ("unseen_source_to_unseen_morphology", source_test, test_subjects),
    ]:
        source_indices = np.flatnonzero(source_mask)
        if not len(source_indices):
            continue
        for source_index in source_indices:
            for target_name in target_names[: min(2, len(target_names))]:
                rest, lengths = subject_rest[target_name], subject_lengths[target_name]
                eval_records.append((source_name, source_index, target_name, rest, lengths))

    # Evaluate each group using a single assembled feature matrix.
    group_metrics = {}
    example_payload = {}
    for group in sorted({r[0] for r in eval_records}):
        rows = [r for r in eval_records if r[0] == group]
        q = np.stack([q_c_all[r[1]] for r in rows])
        lengths = np.stack([r[4] for r in rows]) * 1000.0
        features_group = make_features(q, lengths)
        pred = net.predict((features_group - x_mean) / x_std) * y_std + y_mean
        target = np.stack([target_pose(model_data, theta_all[r[1]], r[3]) for r in rows]) * 1000.0
        direct = np.stack([target_positions_from_directions(positions_from_directions(q[k]), r[3], PARENTS) for k, r in enumerate(rows)])
        direct -= direct[:, :1]
        direct *= 1000.0
        group_metrics[group] = {
            "samples": int(len(rows)),
            "network_joint_rmse_mm": rmse_mm(pred.reshape(-1, 16, 3), target),
            "direct_direction_joint_rmse_mm": rmse_mm(direct, target),
            "network_tip_rmse_mm": rmse_mm(pred.reshape(-1, 16, 3)[:, [3, 6, 9, 12, 15]], target[:, [3, 6, 9, 12, 15]]),
            "direct_direction_tip_rmse_mm": rmse_mm(direct[:, [3, 6, 9, 12, 15]], target[:, [3, 6, 9, 12, 15]]),
        }
        if group == "unseen_source_to_unseen_morphology":
            example_payload = {
                "source": source_fk[rows[0][1]] * 1000.0,
                "target": target[0],
                "network": pred.reshape(-1, 16, 3)[0],
                "direct": direct[0],
            }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), w1=net.w1, b1=net.b1, w2=net.w2, b2=net.b2, w3=net.w3, b3=net.b3, input_mean=x_mean, input_std=x_std, output_mean=y_mean, output_std=y_std, **example_payload)
    report = {
        "data": args.data,
        "samples": int(len(data["theta_h"])),
        "train_source_subjects": train_subjects.tolist(),
        "heldout_source_and_target_subjects": test_subjects.tolist(),
        "epochs": args.epochs,
        "representation": "15 normalized bone directions q_c; target morphology is supplied as 15 target bone lengths",
        "input_source": "MANO FK reconstructed from InterHand theta_h and beta_h; raw InterHand joint_3d is not used until index/frame calibration",
        "metrics": group_metrics,
        "note": "This is a human-to-human proof-of-concept. MANO supplies the synthetic target morphology and pose teacher; the current Custom MANO and robot mapping are unchanged.",
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    lines = ["# Shared human motion space experiment", "", f"train source subjects: {', '.join(train_subjects)}", f"held-out source/target subjects: {', '.join(test_subjects)}", "", "| split | samples | direct direction joint RMSE (mm) | network joint RMSE (mm) | direct tip RMSE (mm) | network tip RMSE (mm) |", "|---|---:|---:|---:|---:|---:|"]
    for name, m in group_metrics.items():
        lines.append(f"| {name} | {m['samples']} | {m['direct_direction_joint_rmse_mm']:.3f} | {m['network_joint_rmse_mm']:.3f} | {m['direct_direction_tip_rmse_mm']:.3f} | {m['network_tip_rmse_mm']:.3f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
