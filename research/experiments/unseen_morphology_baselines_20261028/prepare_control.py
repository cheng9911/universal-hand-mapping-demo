"""Offline same-motion / different-unseen-source control, no error selection."""
from human_model import *
from common import dump,sha,pose_from_rot
import csv,json
WORK=ROOT/'work/unseen_morphology_baselines_20261028'


def prepare():
    out=WORK/'control';out.mkdir(exist_ok=True)
    if (out/'freeze.json').exists():
        cfg=json.loads((out/'freeze.json').read_text())
        for p,h in cfg['sha256'].items():assert sha(out/p)==h
        return
    d=dict(np.load(ROOT/'work/expansion/data.npz'));z=np.load(WORK/'native_target_betas.npz');betas=dict(zip(z['target_index'],z['beta']))
    target=np.flatnonzero(d['target_group']=='test');motion=[]
    for sid in [10,11,24,25,26]:
        ids=np.flatnonzero((d['usage']=='test_unseen')&(d['subject']==sid))
        ids=np.array(sorted(ids,key=lambda i:(str(d['sequence'][i]),int(d['frame'][i]))))
        assert len(ids)>=40
        chosen=ids[np.linspace(0,len(ids)-1,40,dtype=int)];assert len(set(chosen))==40;motion.extend(chosen)
    data=ManoData();observations=[];source_ids=[];source_subject=[];motion_source=[];motion_ids=[];pairs=[];refs=[]
    for mi,i in enumerate(motion):
        for ti in target:
            sid=int(str(d['target_names'][ti]).rsplit('_',1)[1]);index=len(observations)
            observations.append(data.model(betas[ti]).forward(d['theta'][i,1:].reshape(45))[0])
            source_ids.append(f'control_motion{mi:03d}_source{sid}');source_subject.append(sid);motion_source.append(i);motion_ids.append(mi)
            for target_ti in target:
                target_sid=int(str(d['target_names'][target_ti]).rsplit('_',1)[1]);pair_id=f'{source_ids[-1]}_target{target_sid}'
                pairs.append(dict(pair_id=pair_id,source_index=index,source_id=source_ids[-1],source_subject=sid,
                                  motion_id=mi,motion_source_index=int(i),target_index=int(target_ti),target_id=str(d['target_names'][target_ti]),target_subject=target_sid))
                refs.append(pose_from_rot(d['world_rotations'][i:i+1],d['target_rest'][target_ti])[0])
    np.savez_compressed(out/'observations.npz',points21_m=np.array(observations),source_id=np.array(source_ids),source_subject=source_subject,motion_source_index=motion_source,motion_id=motion_ids)
    np.savez_compressed(out/'references.npz',pair_id=np.array([r['pair_id'] for r in pairs]),reference16=np.array(refs))
    with (out/'pairs.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
    dump(out/'freeze.json',dict(motions=200,synthetic_observations=1000,pairs=5000,unseen_source_shapes=5,unseen_target_shapes=5,
        selection='40 deterministic uniformly spaced frame indices per strict unseen real subject; no error-based selection',
        input='Only synthetic21 observations; motion parameters are offline generator/reference only',
        state='Independent pose control: reset state for each observation; S2H repeats current input for first-window padding',
        interpretation='Synthetic morphology intervention, not additional real subjects or captures; accuracy and variation must both be reported',
        sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    print('Control frozen:',len(observations),'observations',len(pairs),'pairs')


if __name__=='__main__':prepare()
