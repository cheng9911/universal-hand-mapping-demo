"""Freeze sample identities only. Method/input protocol is a separate decision.

Run from any directory; never writes the previous experiment or original repo.
"""
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/shared_motion_expansion'))
from common import sha, dump, lengths, pose_from_rot

OLD = ROOT / 'work/expansion'
OUT = ROOT / 'work/unseen_morphology_baselines_20261028'


def write_csv(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'data_freeze.json').exists():
        frozen = json.loads((OUT / 'data_freeze.json').read_text())
        for name, digest in frozen['artifacts_sha256'].items():
            assert sha(OUT / name) == digest, name
        for name, digest in frozen['inherited_files_sha256'].items():
            assert sha(OLD / name) == digest, name
        print('Existing immutable data freeze verified')
        return
    protocol = json.loads((OLD / 'protocol.json').read_text())
    for name, digest in protocol['data_files_sha256'].items():
        assert sha(OLD / name) == digest, name
    d = dict(np.load(OLD / 'data.npz', allow_pickle=False))
    unseen = np.array([10, 11, 24, 25, 26])
    usage_counts = {k: int((d['usage'] == k).sum()) for k in np.unique(d['usage'])}
    assert (d['split'] == 'train').sum() == 12025
    assert (d['split'] == 'val').sum() == 1796
    assert (d['usage'] == 'test_unseen').sum() == 4053
    assert (d['usage'] == 'test_seen_cross_sequence').sum() == 488
    train = np.unique(d['subject'][d['split'] == 'train'])
    assert len(train) == 21 and not set(train) & set(unseen.tolist() + [9])
    assert np.array_equal(np.unique(d['subject'][d['split'] == 'val']), [9])
    assert np.array_equal(np.unique(d['subject'][d['usage'] == 'test_unseen']), unseen)
    assert len(set(d['ids'])) == len(d['ids']) == 18362
    assert np.isfinite(d['source']).all() and np.all(lengths(d['rest']) > 0)
    assert all(str(s) for s in d['sequence'])
    idx = np.flatnonzero(d['usage'] == 'test_unseen')
    # Preserve each source sequence's actual frame order separately for every target.
    ordered = sorted(idx, key=lambda i: (int(d['subject'][i]), str(d['sequence'][i]), int(d['frame'][i]), str(d['ids'][i])))
    target = {int(d['target_names'][i].rsplit('_', 1)[1]): i for i in np.flatnonzero(d['target_group'] == 'test')}
    assert set(target) == set(unseen)
    custom = int(np.flatnonzero(d['target_group'] == 'custom')[0])
    collections = {'main_pairs': [], 'self_diagnostic_pairs': [], 'custom_pairs': []}
    for name, target_list in [('main_pairs', list(target.values())), ('self_diagnostic_pairs', list(target.values())), ('custom_pairs', [custom])]:
        for ti in target_list:
            target_subject = int(d['target_names'][ti].rsplit('_', 1)[1]) if ti != custom else -1
            for i in ordered:
                same = int(d['subject'][i]) == target_subject
                if (name == 'main_pairs' and same) or (name == 'self_diagnostic_pairs' and not same):
                    continue
                pair_key = str(d['ids'][i]) + '->' + str(d['target_names'][ti])
                collections[name].append(dict(pair_id=hashlib.sha256(pair_key.encode()).hexdigest(), source_index=int(i), source_id=str(d['ids'][i]), source_subject=int(d['subject'][i]), sequence=str(d['sequence'][i]), frame=int(d['frame'][i]), target_index=int(ti), target_id=str(d['target_names'][ti]), target_subject=target_subject))
    assert len(collections['main_pairs']) == 16212
    assert len(collections['self_diagnostic_pairs']) == len(collections['custom_pairs']) == 4053
    for name, rows in collections.items():
        assert len({r['pair_id'] for r in rows}) == len(rows)
        write_csv(OUT / (name + '.csv'), rows)
    split_rows = [dict(source_index=i, source_id=str(d['ids'][i]), subject=int(d['subject'][i]), split=str(d['split'][i]), usage=str(d['usage'][i]), sequence=str(d['sequence'][i]), frame=int(d['frame'][i])) for i in range(len(d['ids']))]
    write_csv(OUT / 'source_split.csv', split_rows)
    np.savez_compressed(OUT / 'target_geometry.npz', names=d['target_names'], groups=d['target_group'], rest_m=d['target_rest'], bone_lengths_m=lengths(d['target_rest']))
    # Proof of missing online information, using a training sample only.
    i = int(np.flatnonzero(d['split'] == 'train')[0])
    w0 = d['world_rotations'][i:i+1].copy()
    w1 = w0.copy()
    from scipy.spatial.transform import Rotation
    w1[:, 3] = w1[:, 3] @ Rotation.from_rotvec([0.7, -0.4, 0.2]).as_matrix()
    x0 = pose_from_rot(w0, d['rest'][i])
    x1 = pose_from_rot(w1, d['rest'][i])
    v = x0[0, 15] - x0[0, 3]
    v0 = w0[0, 3].T @ v
    v1 = w1[0, 3].T @ v
    assert np.array_equal(x0, x1)
    local_change = float(np.linalg.norm(v0 - v1) * 1000)
    assert local_change > 1e-6
    dump(OUT / 'observability_check.json', dict(training_source_id=str(d['ids'][i]), changed_joint=3, skeleton16_max_difference_mm=float(abs(x0-x1).max()*1000), distal_frame_relative_vector_difference_mm=local_change, interpretation='Two distinct distal frame orientations give exactly the same 16 joint origins. A local-frame baseline cannot infer the supplied ground-truth orientation uniquely from these observations. Fitting is an explicit adapter, not an exact recovery.'))
    artifacts = {p.name: sha(p) for p in OUT.iterdir() if p.suffix in {'.csv', '.npz', '.json'}}
    dump(OUT / 'data_freeze.json', dict(version=1, scope='Sample identity and geometry freeze only; method and input protocol pending', base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), inherited_protocol_sha256=sha(OLD/'protocol.json'), inherited_files_sha256=protocol['data_files_sha256'], artifacts_sha256=artifacts, usage_counts=usage_counts, training_subjects=train.tolist(), validation_subjects=[9], unseen_subjects=unseen.tolist(), pair_counts={k: len(v) for k,v in collections.items()}, temporal='Ordered by real sequence/frame; no physical time inferred', reference='Same-pose corrected human FK; pose hidden from online algorithms'))
    print(json.dumps({'counts': usage_counts, 'pairs': {k: len(v) for k,v in collections.items()}, 'observability_local_delta_mm': local_change}, indent=2))


if __name__ == '__main__':
    main()
