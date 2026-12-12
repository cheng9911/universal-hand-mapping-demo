#!/usr/bin/env python3
"""Check the curated branch's assets without training or overwriting results."""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np

from mapping_utils import load_mano
from train_shared_human_motion import directions, make_features


ROOT = Path(__file__).resolve().parents[1]


def predict(weights, features):
    x = (features - weights['input_mean']) / weights['input_std']
    x = np.tanh(x @ weights['w1'] + weights['b1'])
    x = np.tanh(x @ weights['w2'] + weights['b2'])
    return (x @ weights['w3'] + weights['b3']) * weights['output_std'] + weights['output_mean']


def main():
    manifest = json.loads((ROOT / 'data/asset_manifest.json').read_text())
    for item in manifest['retained_assets']:
        path = ROOT / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], str(path)

    data = np.load(ROOT / 'artifacts/interhand_unified_human_to_custom_mano.npz', allow_pickle=True)
    assert len(data['human_joints']) == 8247
    subjects = sorted(set(data['subject_id'].astype(str)))
    assert len(subjects) == 10
    model = load_mano(ROOT / 'mano_v1_2/models/MANO_LEFT.pkl')
    assert model['template_joints'].shape == (16, 3)

    urdf = ROOT / 'left/linkerhand_l20_left.urdf'
    mesh_count = 0
    for mesh in ET.parse(urdf).getroot().iter('mesh'):
        filename = mesh.attrib['filename']
        if filename.startswith('package://'):
            filename = filename.split('/', 3)[-1]
        path = urdf.parent / filename
        assert path.is_file(), str(path)
        mesh_count += 1

    fixed = np.load(ROOT / 'artifacts/raw_skeleton_shared_to_custom.npz')
    target = np.load(ROOT / 'artifacts/custom_mano_left_skeleton.npz')
    rest, edges = target['joint_positions'], target['edges']
    lengths = np.linalg.norm(rest[edges[:, 1]] - rest[edges[:, 0]], axis=1) * 1000
    features = make_features(fixed['q_c'], np.broadcast_to(lengths, (8247, 15)))
    decoded = predict(fixed, features).reshape(-1, 16, 3)
    np.testing.assert_allclose(decoded, fixed['network_custom'], rtol=1e-10, atol=1e-9)
    report = json.loads((ROOT / 'artifacts/raw_skeleton_shared_to_custom.json').read_text())
    unseen = np.isin(data['subject_id'].astype(str), report['unseen_subjects'])
    assert not set(report['train_subjects']) & set(report['unseen_subjects'])
    rmse = float(np.sqrt(np.mean((decoded[unseen] - fixed['teacher_custom'][unseen]) ** 2)))
    np.testing.assert_allclose(rmse, report['metrics']['unseen_subject']['network_joint_rmse_mm'], atol=1e-10)

    shared = np.load(ROOT / 'artifacts/shared_human_motion.npz')
    q = directions(shared['source'][None])
    target_example = shared['target']
    example_lengths = np.linalg.norm(target_example[edges[:, 1]] - target_example[edges[:, 0]], axis=1)
    example = predict(shared, make_features(q, example_lengths[None])).reshape(16, 3)
    np.testing.assert_allclose(example, shared['network'], rtol=1e-8, atol=1e-7)

    for item in manifest['local_raw_data']:
        path = ROOT / item['path']
        assert path.is_file() and path.stat().st_size == item['bytes'], str(path)
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(block)
        assert digest.hexdigest() == item['sha256'], str(path)

    print(json.dumps({'status': 'passed', 'samples': 8247, 'subjects': subjects,
        'retained_assets_verified': len(manifest['retained_assets']),
        'raw_files_verified': len(manifest['local_raw_data']), 'urdf_mesh_references': mesh_count,
        'saved_weights_reproduce_outputs': True, 'unseen_teacher_coordinate_rmse_mm': rmse}, indent=2))


if __name__ == '__main__':
    main()
