"""Same frozen pairs, MLP, initialization, coordinate labels, Adam and selection; add an FK skip."""
from experiment import HERE,shadow_rest,summary
from run import features,MLP,PARAMS
from common import dirs,lengths,P,pose_from_rot,sha,reconstruct
import numpy as np
import json,sys
from pathlib import Path


def inputs(q,L,bones,mode):
    vector=L if mode=='length' else bones.reshape(len(q),45)
    x=np.concatenate((q.reshape(len(q),45),vector/.05),axis=1)
    base=q.copy()
    if mode=='geometry':base[:,::3]=bones[:,::3]/L[:,::3,None]
    return x,reconstruct(base,L)


def main(work,h,shadow):
    pilot=work/'multi_robot_condition_pilot_20261030';setting='all' if h=='shadow' else 'leave_'+h
    cfg=json.loads((pilot/'protocol.json').read_text())
    assert sha(pilot/'common.npz')==cfg['common_sha256'] and sha(work/'expansion/data.npz')==cfg['data_sha256']
    conf=cfg['settings'][setting];fname=pilot/setting/'pairs.npz'
    assert sha(fname)==conf['pairs_sha256'] and h not in conf['training_robots'] and h not in conf['validation_targets']
    d=dict(np.load(work/'expansion/data.npz'));c=dict(np.load(pilot/'common.npz'))
    si=c['train_source_indices'];ti=np.load(fname)['target_indices']
    r=c['target_rest_m'];l=lengths(r);b=r[:,1:]-r[:,P[1:]];q=dirs(d['source'])
    assert len(si)==len(ti)==1280000 and (d['usage'][si]=='train').all()
    if h!='shadow':assert list(c['target_names']).index(h) not in ti
    va=c['validation_source_indices'];assert set(d['subject'][va])=={9}
    result={}
    for mode in ['length','geometry']:
        val={}
        for label,t in conf['validation_targets'].items():
            i=np.full(len(va),t);x,base=inputs(q[va],l[i],b[i],mode)
            val[label]=(x,base,pose_from_rot(d['world_rotations'][va],r[t]))
        net=MLP(60 if mode=='length' else 90,128,48,7);state={'step':0};best=float('inf')
        for step in range(5000):
            sl=slice(256*step,256*(step+1));i=si[sl];t=ti[sl]
            x,base=inputs(q[i],l[t],b[t],mode)
            y=(pose_from_rot(d['world_rotations'][i],r[t])-base).reshape(len(i),48)/.1
            net.step(x,y,state,lr=1e-3 if step<3500 else 3e-4)
            if (step+1)%250==0:
                s={k:np.mean(((net.predict(x).reshape(-1,16,3)*.1+base-ref)*1000)**2) for k,(x,base,ref) in val.items()}
                score=np.sqrt(.5*s['human']+.25*s['old_custom']+.25*np.mean([s[k] for k in conf['training_robots']]))
                if score<best:best=score;at=step+1;weights={k:getattr(net,k).copy() for k in PARAMS}
        assert state['step']==5000
        for k,v in weights.items():setattr(net,k,v)
        te=np.flatnonzero(d['usage']=='test_unseen');mean=d['target_rest'][d['target_group']=='train'].mean(0)
        rest=shadow_rest(shadow,mean)[0] if h=='shadow' else r[list(c['target_names']).index(h)]
        target=np.broadcast_to(rest,(len(te),16,3));x,base=inputs(q[te],lengths(target),target[:,1:]-target[:,P[1:]],mode)
        np.testing.assert_allclose(x,features(d['source'][te],target,mode))
        pred=base+net.predict(x).reshape(-1,16,3)*.1
        out=summary(pred,pose_from_rot(d['world_rotations'][te],rest),d['subject'][te])
        out.update(updates=state['step'],best_step=at,validation_weighted_rmse_mm=best)
        result[mode]=out
    (HERE/f'matched_{h}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
