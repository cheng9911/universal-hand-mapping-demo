"""Offline audit. Pass the historical work directory as the sole argument."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/multi_robot_condition_pilot_20261030'))
from run import restore, infer, direct, HANDS
from common import dirs, lengths, pose_from_rot, reconstruct, sha, metrics, FINGERS

PALM = np.arange(0, 15, 3)
MOVING = np.delete(np.arange(15), PALM)


def design(source):
    q = dirs(source)
    palm = q[:, PALM].reshape(len(q), 15)
    moving = q[:, MOVING].reshape(len(q), 30)
    return np.column_stack([np.ones(len(q)), palm, moving,
                            (palm[:, :, None]*moving[:, None, :]).reshape(len(q), -1)])


def fit(source, canonical):
    # Fit direction corrections from training humans to their mean rest template.
    x = design(source)
    y = (dirs(canonical)-dirs(source))[:, MOVING].reshape(len(x), -1)
    return np.linalg.solve(x.T @ x + 0.01*np.eye(x.shape[1]), x.T @ y)


def decode(source, rest, weights):
    q = dirs(source).copy()
    q[:, PALM] = dirs(rest)[PALM]
    q[:, MOVING] += (design(source) @ weights).reshape(len(q), 10, 3)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return reconstruct(q, np.broadcast_to(lengths(rest), (len(q), 15)))


def profile(pred, ref):
    e = (pred-ref)*1000
    s = (e[:, 1:]**2).reshape(len(e), 5, 3, 3).sum((0, 3))
    bias = np.mean(e, axis=0)
    return dict(metrics(pred, ref), bias_mse_pct=100*np.mean(bias**2)/np.mean(e**2),
                finger_sse_pct=dict(zip(FINGERS, 100*s.sum(1)/(e**2).sum())),
                depth_rmse_mm=np.sqrt(s.sum(0)/(len(e)*15)).tolist(),
                joint_rmse_mm=np.sqrt(np.mean(e**2, axis=(0, 2))).tolist())


def main(work):
    pilot = work/'multi_robot_condition_pilot_20261030'
    protocol = json.loads((pilot/'protocol.json').read_text())
    for f, digest in protocol['code_sha256'].items():
        assert sha(ROOT/f) == digest, f
    assert sha(work/'expansion/data.npz') == protocol['data_sha256']
    assert sha(pilot/'common.npz') == protocol['common_sha256']
    d = dict(np.load(work/'expansion/data.npz'))
    c = dict(np.load(pilot/'common.npz'))
    train = np.flatnonzero(d['usage']=='train')
    test = np.flatnonzero(d['usage']=='test_unseen')
    va = c['validation_source_indices']
    assert set(train) == set(c['train_source_indices'])
    assert np.all(d['usage'][va]=='validation')
    assert not set(d['subject'][train]) & set(d['subject'][np.r_[va,test]])
    assert len(test)==4053 and len(train)==12025
    mean = d['target_rest'][d['target_group']=='train'].mean(0)
    weights = fit(d['source'][train], pose_from_rot(d['world_rotations'][train], mean))
    src = d['source'][test]
    results = {}
    for h in HANDS:
        idx = list(c['target_names']).index(h)
        rest = c['target_rest_m'][idx]
        np.testing.assert_allclose(dirs(rest)[MOVING], dirs(mean)[MOVING], atol=1e-10)
        ref = pose_from_rot(d['world_rotations'][test], rest)
        target = np.broadcast_to(rest, ref.shape)
        result = results[h] = {}
        for setting in ['all', 'leave_'+h]:
            folder = pilot/setting
            cfg = protocol['settings'][setting]
            assert sha(folder/'pairs.npz') == cfg['pairs_sha256']
            ti = np.load(folder/'pairs.npz')['target_indices']
            assert (idx in ti) == (setting=='all')
            assert (idx in cfg['validation_targets'].values()) == (setting=='all')
            assert not np.isin(ti, np.flatnonzero(np.isin(d['target_group'], ['test','aug_test','val']))).any()
            z = np.load(folder/'test_outputs.npz')
            mask = z['target_indices']==idx
            np.testing.assert_array_equal(z['source_indices'][mask], test)
            np.testing.assert_allclose(z['reference_m'][mask], ref, atol=1e-12)
            for mode in ['length','geometry']:
                pred = infer(restore(folder/(mode+'_best.npz'),mode), src, target, mode)
                np.testing.assert_allclose(pred, z[mode+'_m'][mask], atol=1e-10)
                key = setting+'_'+mode
                result[key] = profile(pred, ref)
                if setting!='all':
                    # Translate each whole finger to its known target base.
                    fixed = pred.copy()
                    fingers = fixed[:,1:].reshape(len(src),5,3,3)
                    fingers += (rest[1+PALM]-fingers[:,:,0])[:,:,None,:]
                    result[key+'_base_fixed'] = profile(fixed, ref)
        rng = np.random.default_rng(20261210)
        noise = rng.normal(size=src.shape)
        for sigma in [0.5, 1.0, 2.0]:
            noisy = src + sigma*0.001*noise
            result[f"noise_{sigma}_mm"] = {key:metrics(pred,ref)["coordinate_rmse_mm"] for key,pred in [("analytic",direct(noisy,target,True)),("ridge",decode(noisy,rest,weights))]}
        for key, pred in [('analytic', direct(src,target,True)), ('ridge', decode(src,rest,weights))]:
            result[key] = profile(pred,ref)
            result[key]['by_subject'] = {str(s):metrics(pred[d['subject'][test]==s],ref[d['subject'][test]==s])['coordinate_rmse_mm'] for s in np.unique(d['subject'][test])}
            assert result[key]['bone_length_mae_mm'] < 1e-9
    for h in ['linker']+HANDS:
        result = results.setdefault(h,{})
        for route in ['reference','geometry_7','geometry_17','geometry_27']:
            z = np.load(work/'multi_robot_ik_revalidation_matched_20261030'/h/(route+'.npz'))
            np.testing.assert_array_equal(z['source_indices'],test)
            result['ik_'+route] = profile(z['prediction_robot_m'],z['reference_robot_m'])
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main(Path(sys.argv[1]))
