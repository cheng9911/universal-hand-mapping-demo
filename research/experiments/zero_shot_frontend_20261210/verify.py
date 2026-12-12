from inference import ZeroShotDecoder
from experiment import HERE,shadow_rest,lengths,summary,pose_from_rot
from pathlib import Path
import json,sys
import numpy as np

work=Path(sys.argv[1]);shadow=Path(sys.argv[2])
d=dict(np.load(work/'expansion/data.npz')); c=dict(np.load(work/'multi_robot_condition_pilot_20261030/common.npz'))
r=json.loads((HERE/'results.json').read_text());meta=json.loads((HERE/'metadata.json').read_text())
idx=d['usage']=='test_unseen';sub=d['subject'][idx];src=d['source'][idx]
assert len(src)==4053 and set(sub)=={10,11,24,25,26}
mean=d['target_rest'][d['target_group']=='train'].mean(0)
names=list(c['target_names']);bankidx=names.index('custom_urdf_sized_human_skeleton')
for h,rows in r.items():
    entry=meta['splits'][h];assert h not in entry['training_targets']
    bank=np.stack([c['target_rest_m'][bankidx if k=='old_custom' else names.index(k)] for k in entry['training_targets']])
    rest=shadow_rest(shadow,mean)[0] if h=='shadow' else c['target_rest_m'][names.index(h)]
    ref=pose_from_rot(d['world_rotations'][idx],rest)
    paired=json.loads((HERE/f'matched_{h}.json').read_text())
    for mode in ['length','geometry']:
        assert paired[mode]['updates']==5000 and paired[mode]['best_step']%250==0
        assert np.isfinite(paired[mode]['rmse'])
        for quality,sigma in [('clean',0),('aug',1)]:
            dec=ZeroShotDecoder(HERE/f'motion_{quality}.npz')
            noisy=src+.001*sigma*np.random.default_rng(20261210).normal(size=src.shape)
            got=dec.geometry(noisy,rest) if mode=='geometry' else dec.length_only(noisy,lengths(rest),bank)
            assert np.abs(lengths(got)-lengths(rest)).max()<1e-12
            saved=rows[str(sigma)][quality+'_'+mode]['7']['rmse']
            np.testing.assert_allclose(summary(got,ref,sub)['rmse'],saved,rtol=1e-10)
    for model in ['clean_length','clean_geometry']:
        for seed,rec in rows['0'][model].items():
            old=rows['0']['old_'+model.split('_')[1]]
            assert all(x<old['subject'][s] for s,x in rec['subject'].items())
    print(h,'verified',len(src),'frames; matched',paired['length']['rmse'],paired['geometry']['rmse'])
