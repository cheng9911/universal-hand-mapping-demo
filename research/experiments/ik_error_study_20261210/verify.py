"""Verify all aggregate artifacts, physical constraints, reference replay and lower bounds."""
from pathlib import Path
import json
from math import isclose
here=Path(__file__).resolve().parent
def load(stage,h):
    return json.loads((here/'results'/f'{stage}_{h}.json').read_text())
for h in ['inspire','ability','svh','linker']:
    t=load('test',h);v=load('validation',h);g=load('grid',h);o=load('orbit',h)
    old=t['hybrid'];new=t['position'];key='coordinate_rmse_mm'
    assert t['n']==g['n']==4053 and t['subject_ids']==[10,11,24,25,26]
    assert v['n']==96 and set(v['subject_ids'])=={9}
    assert v['reachable'][key]<0.01
    assert all(s[1]<s[0] for s in t['paired']['by_subject_old_new'].values())
    if h!='linker':
        prev=json.loads((here.parent/'holdout_audit_20261210'/f'ik_{h}.json').read_text())
        assert isclose(prev['ridge'][key],old[key],abs_tol=1e-8)
        assert isclose(prev['reference'][key],t['ideal_hybrid_archived'][key],abs_tol=1e-8)
    assert len(g['sites'])==16 and g['lower_bound_coordinate_rmse_mm']<=t['ideal_position'][key]
    for j,s in enumerate(g['sites']):
        assert s['minimum_3d_rms_mm']<=3**.5*t['ideal_position']['joint_rmse_mm'][j]+1e-6
    assert o['archived_fk_max_distance_mm']<1e-5
    for r in [old,new,t['ideal_position']]:
        assert r['n']==4053 and r['full_limit_violation_rad']<1e-10 and r['affine_error_rad']<1e-10
    if new['failed']:
        r=load('retry',h)
        assert r['n']==4053 and len(r['retried_frames'])==new['failed']
        assert r['full_limit_violation_rad']<1e-10 and r['affine_error_rad']<1e-10
        print(h,'retry',r['failed'],r[key],r['retried_frames'])
    print(h, 'hybrid, position, conservative bound',old[key],new[key],g['lower_bound_coordinate_rmse_mm'])
