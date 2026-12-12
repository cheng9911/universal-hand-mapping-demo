"""Check published values, front-end controls, and paired IK replay."""
from pathlib import Path
import json
import numpy as np

here = Path(__file__).resolve().parent
data = json.loads((here/'metrics.json').read_text())
for h, baseline, included in [('inspire',13.805,1.798),('ability',5.660,1.673),('svh',10.023,1.628)]:
    r = data[h]
    key = 'coordinate_rmse_mm'
    old = r['leave_'+h+'_length']
    assert abs(old[key]-baseline)<0.0005
    assert abs(r['all_length'][key]-included)<0.0005
    assert r['ridge'][key] < r['analytic'][key] < old[key]
    assert set(r['ridge']['by_subject'])=={'10','11','24','25','26'}
    ik = json.loads((here/f'ik_{h}.json').read_text())
    for rec in [*ik.values(),old,r['analytic'],r['ridge']]:
        assert rec['n']==4053 and np.isfinite(rec[key])
    for rec in ik.values():
        assert rec['max_limit_violation_rad']<1e-9
    assert abs(r["ik_reference"][key]-ik["reference"][key]) < 1e-6
    assert all(v["fallback"]==0 for v in ik.values())
    print(h, 'historical vs current reference', r['ik_reference'][key],ik['reference'][key])
    print([(k,round(v[key],5),v['failed'],v['fallback']) for k,v in ik.items()])
    print('change %',100*(1-ik['ridge'][key]/ik['held_out'][key]))
