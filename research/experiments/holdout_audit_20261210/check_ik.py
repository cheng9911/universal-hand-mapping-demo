"""Paired offline IK diagnostic, all 4,053 test frames per hand."""
from replay import ROOT, fit, decode, restore, infer, pose_from_rot, profile, sha, HANDS
import sys
import json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(ROOT/'experiments/cross_robot_custom_20261030'))
from prepare import Model, sites_for, PATHS


def main(work, h):
    folder = work/'cross_robot_custom_20261030'/h
    cfg = json.loads((folder/'protocol.json').read_text())
    if len(sys.argv)>3:
        PATHS[h] = Path(sys.argv[3])
    assert sha(PATHS[h]) == cfg['urdf_sha256']
    assert sha(folder/'geometry.npz') == cfg['geometry_sha256']
    assert sha(work/'expansion/data.npz') == cfg['data_sha256']
    g = dict(np.load(folder/'geometry.npz'))
    m = Model(PATHS[h])
    m.set_sites(sites_for(h,m,g['virtual_marker_ratios'],cfg['virtual_markers_authorized']))
    d = dict(np.load(work/'expansion/data.npz'))
    tr = d['usage']=='train'
    test = np.flatnonzero(d['usage']=='test_unseen')
    ix = test
    assert len(set(ix))==4053
    rest, C = g['custom_rest_m'], g['human_to_robot']
    mean = d['target_rest'][d['target_group']=='train'].mean(0)
    w = fit(d['source'][tr],pose_from_rot(d['world_rotations'][tr],mean))
    src = d['source'][ix]
    ref = pose_from_rot(d['world_rotations'][ix],rest)
    path = work/'multi_robot_condition_pilot_20261030'/('leave_'+h)/'length_best.npz'
    old = infer(restore(path,'length'),src,np.broadcast_to(rest,ref.shape),'length')
    results = {}
    for name,pred in [('held_out',old),('ridge',decode(src,rest,w)),('reference',ref)]:
        outputs = [m.solve(p@C.T) for p in pred]
        stats = [o[3] for o in outputs]
        results[name] = dict(profile(np.stack([o[2] for o in outputs]),ref@C.T),
            failed=sum(not st['success'] for st in stats),
            fallback=sum(st['fallback'] for st in stats),
            max_limit_violation_rad=max(st['full_limit_violation_rad'] for st in stats))
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
