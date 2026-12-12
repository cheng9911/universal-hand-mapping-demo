#!/usr/bin/env python3
"""Convert available public hand datasets into the project training schema.

The adapters are intentionally conservative: they use released MANO fits when
available and never silently invent a subject/object label. Dataset roots are
optional, so the command can also produce a manifest on a machine that does
not yet have licensed downloads.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import zipfile
from pathlib import Path

import numpy as np

from mapping_utils import (
    fk,
    geometry_teacher,
    load_mano,
    mano_rest_joints,
    ManoUnpickler,
    target_parents,
)
from scipy.spatial.transform import Rotation


def _load_npz(path):
    with np.load(path, allow_pickle=True) as data:
        if len(data.files) == 1:
            value = data[data.files[0]]
            if value.shape == () and isinstance(value.item(), dict):
                return value.item()
        return {key: data[key] for key in data.files}


def _load_serialized(path):
    if path.suffix.lower() == ".npz":
        return _load_npz(path)
    if path.suffix.lower() in {".pkl", ".pickle"}:
        with open(path, "rb") as handle:
            return pickle.load(handle, encoding="latin1")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _walk(obj, wanted):
    """Yield values from nested dict/list objects whose key matches wanted."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in wanted:
                yield value
            yield from _walk(value, wanted)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _walk(value, wanted)


def _first_array(obj, names, min_last_dim=None):
    names = {str(name).lower() for name in names}
    for value in _walk(obj, names):
        try:
            array = np.asarray(value)
        except Exception:
            continue
        if array.dtype.kind not in "biufc":
            continue
        if min_last_dim is None or (array.ndim and array.shape[-1] >= min_last_dim):
            return np.asarray(array, dtype=float)
    return None


def _as_time(array, width):
    if array is None:
        return None
    array = np.asarray(array, dtype=float)
    if array.ndim == 1:
        if array.size % width:
            return None
        array = array.reshape(-1, width)
    elif array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    if array.shape[-1] < width:
        return None
    return array[:, :width]


def _pose_from_object(obj):
    fullpose = _first_array(obj, {"fullpose", "mano_pose", "pose"}, 45)
    global_orient = _first_array(obj, {"global_orient", "global_orientation", "root_orient", "wrist_pose"}, 3)
    hand_pose = _first_array(obj, {"hand_pose", "pose_hand", "handpose", "right_hand_pose", "left_hand_pose"}, 45)
    if fullpose is not None and fullpose.shape[-1] >= 48:
        return _as_time(fullpose, 48).reshape(-1, 16, 3)
    hand_pose = _as_time(hand_pose, 45)
    if hand_pose is None:
        return None
    hand_pose = hand_pose.reshape(-1, 15, 3)
    if global_orient is None:
        root = np.zeros((len(hand_pose), 1, 3), dtype=float)
    else:
        root = _as_time(global_orient, 3).reshape(-1, 1, 3)
        if len(root) == 1 and len(hand_pose) > 1:
            root = np.repeat(root, len(hand_pose), axis=0)
    n = min(len(root), len(hand_pose))
    return np.concatenate([root[:n], hand_pose[:n]], axis=1)


def _betas_from_object(obj, n):
    betas = _first_array(obj, {"betas", "beta", "shape", "hand_shape"}, 10)
    if betas is None:
        return np.zeros((n, 10), dtype=float)
    betas = np.asarray(betas, dtype=float).reshape(-1, betas.shape[-1])[:, :10]
    if len(betas) == 1 and n > 1:
        betas = np.repeat(betas, n, axis=0)
    if len(betas) < n:
        betas = np.pad(betas, ((0, n - len(betas)), (0, 0)), mode="edge")
    return betas[:n]


def _contact_scalar(obj, n):
    contact = _first_array(obj, {"contact", "contact_map", "contactmap", "contact_labels"})
    if contact is None:
        return np.zeros(n, dtype=float)
    contact = np.asarray(contact, dtype=float)
    if contact.ndim == 0:
        return np.full(n, float(contact > 0))
    if contact.ndim == 1:
        values = contact > 0
    else:
        values = np.mean(contact > 0, axis=tuple(range(1, contact.ndim)))
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) == 1 and n > 1:
        values = np.repeat(values, n)
    return np.pad(values[:n], (0, max(0, n - len(values))), mode="edge")[:n]


def _records_from_pose(pose, betas, dataset, subject, sequence, model, target_rest, parents, contact=None, human_joints_override=None):
    if pose is None:
        return []
    pose = np.asarray(pose, dtype=float).reshape(-1, 16, 3)
    betas = _betas_from_object({"betas": betas}, len(pose))
    records = []
    for index, theta in enumerate(pose):
        rest = mano_rest_joints(model, betas[index])
        if human_joints_override is not None:
            human_joints = np.asarray(human_joints_override[index], dtype=float)
        else:
            human_joints, _ = fk(rest, theta, model["parents"])
        teacher_theta, teacher_joints, target_positions = geometry_teacher(human_joints, target_rest, parents)
        records.append({
            "beta_h": betas[index],
            "theta_h": theta,
            "human_joints": human_joints,
            "theta_R_geo": theta.copy(),
            "target_joints_geo": fk(target_rest, theta, parents)[0],
            "theta_R_teacher": teacher_theta,
            "target_joints_teacher": teacher_joints,
            "target_positions_from_directions": target_positions,
            "contact_scalar": float(contact[index]) if contact is not None and index < len(contact) else 0.0,
            "source_dataset": dataset,
            "subject_id": str(subject),
            "sequence_id": str(sequence),
        })
    return records


def load_interhand(root, split, limit, model, target_rest, parents):
    root = Path(root)
    candidates = sorted(root.rglob(f"*{split}*MANO_NeuralAnnot.json"))
    candidates += sorted(root.rglob(f"*{split}_MANO.json"))
    if not candidates:
        return [], {"status": "missing_annotation", "root": str(root)}
    # Prefer the released machine fits when both machine and human variants exist.
    candidates.sort(key=lambda path: (0 if "machine_annot" in str(path) else 1 if "NeuralAnnot" in path.name else 2, str(path)))
    data = json.loads(candidates[0].read_text())
    variant_dir = candidates[0].parent
    joint_candidates = sorted(variant_dir.glob(f"*{split}*joint_3d.json"))
    joints_data = json.loads(joint_candidates[0].read_text()) if joint_candidates else {}
    subject_map = {}
    subject_file = next(iter(root.rglob("subject.txt")), None)
    if subject_file:
        for line in subject_file.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) >= 2:
                sid = fields[0]
                for capture_path in fields[1:-1]:
                    subject_map[capture_path.split("/")[-1]] = sid
    left_map = [41, 28, 27, 26, 32, 31, 30, 40, 39, 38, 36, 35, 34, 24, 23, 22]
    records = []
    filtered_quality = 0
    for capture, frames in data.items():
        if not isinstance(frames, dict):
            continue
        for frame, hands in frames.items():
            left = hands.get("left") if isinstance(hands, dict) else None
            if not isinstance(left, dict) or "pose" not in left:
                continue
            pose = np.asarray(left["pose"], dtype=float).reshape(-1, 3)
            if len(pose) != 16:
                continue
            beta = np.asarray(left.get("shape", np.zeros(10)), dtype=float).reshape(-1)[:10]
            trans = np.asarray(left.get("trans", np.zeros(3)), dtype=float).reshape(-1)
            human_override = None
            joint_frame = joints_data.get(str(capture), {}).get(str(frame))
            if isinstance(joint_frame, dict) and "world_coord" in joint_frame:
                world = np.asarray(joint_frame["world_coord"], dtype=float) / 1000.0
                valid = np.asarray(joint_frame.get("joint_valid", np.ones(len(world))), dtype=float)
                if len(world) >= 42 and valid[21:42].sum() >= 16:
                    left_world = world[left_map]
                    human_override = (left_world - left_world[0])[None]
                    # Reject occasional triangulation outliers before they
                    # contaminate the geometric teacher. A normal hand is
                    # below 0.4 m in wrist coordinates and no single bone is
                    # expected to exceed 0.25 m.
                    bone_lengths = np.linalg.norm(np.asarray(human_override[0])[1:] - np.asarray(human_override[0])[parents[1:]], axis=1)
                    if np.linalg.norm(human_override[0], axis=1).max() > 0.4 or bone_lengths.max() > 0.25:
                        filtered_quality += 1
                        continue
            subject = subject_map.get(f"Capture{capture}", f"capture_{capture}")
            one = _records_from_pose(pose[None], beta[None], "InterHand2.6M", subject, frame, model, target_rest, parents, human_joints_override=human_override)
            if one:
                one[0]["wrist_translation"] = trans
                records.extend(one)
            if limit and len(records) >= limit:
                return records[:limit], {"status": "ok", "annotation": str(candidates[0]), "joint_3d": str(joint_candidates[0]) if joint_candidates else None, "uses_joint_3d": bool(joint_candidates), "filtered_quality": filtered_quality}
    return records, {"status": "ok", "annotation": str(candidates[0]), "joint_3d": str(joint_candidates[0]) if joint_candidates else None, "uses_joint_3d": bool(joint_candidates), "filtered_quality": filtered_quality}


def load_grab(root, limit, model, target_rest, parents):
    root = Path(root)
    files = sorted(root.glob("grab/s*/*.npz")) + sorted(root.glob("s*/*.npz")) + sorted(root.rglob("grab/s*/*.npz"))
    records = []
    for path in dict.fromkeys(files):
        try:
            obj = _load_serialized(path)
            pose = _pose_from_object(obj)
            if pose is None:
                continue
            betas = _betas_from_object(obj, len(pose))
            contact = _contact_scalar(obj, len(pose))
            subject = next((part for part in path.parts if re.fullmatch(r"s\d+", part)), path.parent.name)
            records.extend(_records_from_pose(pose, betas, "GRAB", subject, path.stem, model, target_rest, parents, contact))
        except Exception as exc:
            print(f"[warn] skip GRAB {path}: {exc}")
        if limit and len(records) >= limit:
            break
    return records[:limit] if limit else records, {"status": "ok" if records else "no_supported_files", "files_seen": len(files)}


def load_contactpose(root, limit, model, target_rest, parents):
    root = Path(root)
    files = sorted(root.rglob("*.npz")) + sorted(root.rglob("*.pkl"))
    records = []
    for path in files:
        if not any(token in path.name.lower() for token in ("pose", "grasp", "mano", "hand")):
            continue
        try:
            obj = _load_serialized(path)
            pose = _pose_from_object(obj)
            if pose is None:
                continue
            betas = _betas_from_object(obj, len(pose))
            contact = _contact_scalar(obj, len(pose))
            subject_match = re.search(r"(?:participant|p)[_\-]?(\d+)", str(path), flags=re.I)
            subject = f"p{subject_match.group(1)}" if subject_match else path.parent.name
            records.extend(_records_from_pose(pose, betas, "ContactPose", subject, path.stem, model, target_rest, parents, contact))
        except Exception as exc:
            print(f"[warn] skip ContactPose {path}: {exc}")
        if limit and len(records) >= limit:
            break
    return records[:limit] if limit else records, {"status": "ok" if records else "no_supported_files", "files_seen": len(files)}


def _mirror_axis_angle(theta):
    """Reflect right-hand local rotations into the left-hand convention."""
    reflection = np.diag([-1.0, 1.0, 1.0])
    theta = np.asarray(theta, dtype=float).reshape(-1, 3)
    return np.stack([Rotation.from_matrix(reflection @ Rotation.from_rotvec(rot).as_matrix() @ reflection).as_rotvec() for rot in theta]).reshape(-1, 16, 3)


def _contact_fraction(ply_path):
    try:
        import trimesh
        mesh = trimesh.load(ply_path, process=False)
        colors = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=float).mean(axis=1)
        return float(np.mean(colors > 0.0))
    except Exception:
        return 0.0


def load_contactpose_sample(root, limit, target_model, target_rest, parents):
    """Read the official ContactPose sample's no-image full28/use subset.

    The sample stores OpenPose-order 21 joints in object coordinates and a
    15-component PCA MANO fit per grasp. Only valid right-hand frames are used;
    their wrist-centered coordinates are reflected for the left-hand target.
    """
    root = Path(root)
    grasp_files = sorted((root / "grasps" / "full28_use").glob("*.zip"))
    if not grasp_files:
        return [], {"status": "missing_full28_use_grasps", "root": str(root)}
    right_model = load_mano("mano_v1_2/models/MANO_RIGHT.pkl")
    openpose_to_target = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3]
    records = []
    skipped = 0
    for grasp_zip in grasp_files:
        object_name = grasp_zip.stem
        try:
            with zipfile.ZipFile(grasp_zip) as archive:
                prefix = object_name + "/"
                annotations = json.loads(archive.read(prefix + "annotations.json"))
                mano_entries = json.loads(archive.read(prefix + "mano_fits_15.json"))
            if len(mano_entries) < 2 or not mano_entries[1].get("valid", False):
                skipped += 1
                continue
            mano = mano_entries[1]
            pose_pca = np.asarray(mano["pose"], dtype=float)
            # load_mano intentionally exposes only geometry; read PCA arrays from
            # the same model with the project unpickler for the ContactPose fit.
            with open("mano_v1_2/models/MANO_RIGHT.pkl", "rb") as handle:
                raw = ManoUnpickler(handle, encoding="latin1").load()
            comps = np.asarray(raw["hands_components"], dtype=float)[: len(pose_pca) - 3]
            mean = np.asarray(raw["hands_mean"], dtype=float)
            full_pose = np.concatenate([pose_pca[:3], mean + pose_pca[3:] @ comps]).reshape(16, 3)
            left_pose = _mirror_axis_angle(full_pose)[0]
            beta = np.asarray(mano.get("betas", np.zeros(10)), dtype=float)[:10]
            contact_path = root / "full28_use" / object_name / f"{object_name}.ply"
            contact_value = _contact_fraction(contact_path) if contact_path.exists() else 0.0
            for frame_index, frame in enumerate(annotations.get("frames", [])):
                hands = annotations.get("hands", [])
                if len(hands) < 2 or not hands[1].get("valid", False):
                    continue
                joints = np.asarray(hands[1].get("joints", []), dtype=float)
                if joints.shape != (21, 3):
                    continue
                joints = joints[openpose_to_target]
                joints = joints - joints[0]
                joints[:, 0] *= -1.0
                one = _records_from_pose(left_pose[None], beta[None], "ContactPose", str(annotations.get("participant", "28")), f"{object_name}_{frame_index:04d}", target_model, target_rest, parents, np.asarray([contact_value]), human_joints_override=joints[None])
                records.extend(one)
                if limit and len(records) >= limit:
                    return records[:limit], {"status": "ok", "files_seen": len(grasp_files), "objects": len({r['sequence_id'].split('_')[0] for r in records}), "contact_features": True, "skipped_grasps": skipped}
        except Exception as exc:
            print(f"[warn] skip ContactPose sample {grasp_zip}: {exc}")
            skipped += 1
    return records[:limit] if limit else records, {"status": "ok" if records else "no_valid_sample_grasps", "files_seen": len(grasp_files), "contact_features": True, "skipped_grasps": skipped}


def load_synthetic(path, model, target_rest, parents):
    data = np.load(path, allow_pickle=True)
    records = []
    for index in range(len(data["beta_h"])):
        target_geo = data["target_joints_geo"] if "target_joints_geo" in data else data["target_joints"]
        records.append({
            key: data[key][index] for key in (
                "beta_h", "theta_h", "human_joints", "theta_R_geo",
                "theta_R_teacher", "target_joints_teacher", "target_positions_from_directions",
            ) if key in data
        })
        records[-1]["target_joints_geo"] = target_geo[index]
        records[-1].update({"contact_scalar": 0.0, "source_dataset": "synthetic", "subject_id": f"synthetic_{index:05d}", "sequence_id": str(index)})
    return records, {"status": "ok", "samples": len(records), "path": str(path)}


def write_dataset(records, out, manifest):
    if not records:
        raise RuntimeError("No samples were found. See manifest for dataset root and access status.")
    beta = np.stack([r["beta_h"] for r in records])
    size_score = np.linalg.norm(beta, axis=1)
    q1, q2 = np.quantile(size_score, [1 / 3, 2 / 3])
    size_bin = np.where(size_score <= q1, "small", np.where(size_score <= q2, "medium", "large"))
    for record, size in zip(records, size_bin):
        record["size_bin"] = size
    arrays = {}
    for key in ("beta_h", "theta_h", "human_joints", "theta_R_geo", "target_joints_geo", "theta_R_teacher", "target_joints_teacher", "target_positions_from_directions", "contact_scalar"):
        arrays[key] = np.stack([r[key] for r in records])
    for key in ("source_dataset", "subject_id", "sequence_id", "size_bin"):
        arrays[key] = np.asarray([r[key] for r in records], dtype=str)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    manifest["samples"] = len(records)
    manifest["output"] = str(out)
    Path(str(out).replace(".npz", ".json")).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interhand-root")
    parser.add_argument("--grab-root")
    parser.add_argument("--contactpose-root")
    parser.add_argument("--contactpose-sample-root")
    parser.add_argument("--synthetic-path", default="artifacts/synthetic_human_to_custom_mano.npz")
    parser.add_argument("--mano", default="mano_v1_2/models/MANO_LEFT.pkl")
    parser.add_argument("--target", default="artifacts/custom_mano_left_skeleton.npz")
    parser.add_argument("--out", default="artifacts/unified_human_to_custom_mano.npz")
    parser.add_argument("--limit-per-source", type=int, default=0)
    args = parser.parse_args()
    model = load_mano(args.mano)
    target = np.load(args.target, allow_pickle=True)
    target_rest = np.asarray(target["joint_positions"], dtype=float)
    parents = target_parents(target["edges"])
    records, manifest = [], {"schema_version": 2, "side": "left", "sources": {}}
    if args.synthetic_path and Path(args.synthetic_path).exists():
        source_records, status = load_synthetic(args.synthetic_path, model, target_rest, parents)
        records.extend(source_records)
        manifest["sources"]["synthetic"] = status
    if args.interhand_root:
        source_records, status = load_interhand(args.interhand_root, "train", args.limit_per_source, model, target_rest, parents)
        records.extend(source_records)
        manifest["sources"]["InterHand2.6M"] = status
    if args.grab_root:
        source_records, status = load_grab(args.grab_root, args.limit_per_source, model, target_rest, parents)
        records.extend(source_records)
        manifest["sources"]["GRAB"] = status
    if args.contactpose_root:
        source_records, status = load_contactpose(args.contactpose_root, args.limit_per_source, model, target_rest, parents)
        records.extend(source_records)
        manifest["sources"]["ContactPose"] = status
    if args.contactpose_sample_root:
        source_records, status = load_contactpose_sample(args.contactpose_sample_root, args.limit_per_source, model, target_rest, parents)
        records.extend(source_records)
        manifest["sources"]["ContactPose_sample"] = status
    write_dataset(records, args.out, manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
