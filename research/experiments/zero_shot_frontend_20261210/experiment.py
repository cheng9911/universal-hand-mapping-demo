"""Train on humans and score target-held-out front ends; no IK or robot actuation."""
import argparse,json,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'holdout_audit_20261210'))
from replay import PALM,MOVING,fit,decode,design,restore,infer,direct,sha
from common import dirs,lengths,reconstruct,pose_from_rot,P,frame

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def shadow_rest(path,mean):
    # Rigid transforms at zero joint angles. Keep three distinct joint origins per finger.
    robot=ET.parse(path)
    nodes={}
    for j in robot.findall('joint'):
        origin=j.find('origin');T=np.eye(4)
        if origin is not None:
            T[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
        if j.get('type')=='prismatic':raise ValueError('check neutral translation')
        nodes[j.find('child').get('link')]=(j.find('parent').get('link'),T)
        lim=j.find('limit')
        if lim is not None and not float(lim.get('lower','-inf'))<=0<=float(lim.get('upper','inf')):
            raise ValueError('zero outside a joint range')
    def world(name):
        if name not in nodes:return np.eye(4)
        parent,T=nodes[name];return world(parent)@T
    sites=['palm']+[prefix+suffix for prefix in ['ff','mf','lf','rf','th'] for suffix in ['proximal','middle','distal']]
    xyz=np.stack([world(s)[:3,3] for s in sites]);xyz-=xyz[0].copy()
    aligned=xyz@frame(xyz)@frame(mean).T
    assert np.all(lengths(aligned)>0.001)
    return aligned,sites


def palm_from_length(bones,bank,kind):
    # Only the length vector of the query is used. Bank contains allowed robot training rests.
    L=lengths(bank);D=dirs(bank)[:,PALM];z=np.log(bones);X=np.log(L)
    dist=np.sqrt(np.mean((X-z)**2,axis=1))
    if kind=='ridge':
        xc=X-X.mean(0);dc=D-D.mean(0)
        alpha=np.linalg.solve(xc@xc.T+0.2*np.eye(len(X)),dc.reshape(len(X),-1))
        return unit(D.mean(0)+((z-X.mean(0))@xc.T@alpha).reshape(5,3))
    if kind=='mean':w=np.ones(len(bank))
    elif kind=='nearest':w=np.eye(len(bank))[np.argmin(dist)]
    else:w=1/np.maximum(dist,1e-8)**2
    return unit(np.average(D,axis=0,weights=w))

def select_palm(bank):
    scores={}
    for kind in ['mean','nearest','inverse','ridge']:
        loss=[]
        for i,r in enumerate(bank):
            L=lengths(r);p=palm_from_length(L,np.delete(bank,i,axis=0),kind)
            loss.append(np.mean(((p-dirs(r)[PALM])*L[PALM,None])**2))
        scores[kind]=float(np.sqrt(np.mean(loss))*1000)
    return min(scores,key=scores.get),scores


def motion_features(src,proj,phase):
    q=dirs(src).reshape(len(src),-1)
    return np.column_stack([design(src),np.sqrt(2/proj.shape[1])*np.cos(q@proj+phase)])

def train_motion(src,world,mean,seed,noisy):
    # Random features are initialized without using target morphologies.
    rng=np.random.default_rng(seed)
    proj=rng.normal(size=(45,384))*0.7;phase=rng.uniform(-np.pi,np.pi,384)
    canon=dirs(pose_from_rot(world,mean))[:,MOVING]
    mat=world[:,P[1:][MOVING]].reshape(len(src),-1)
    gram=rhs=None
    for sigma in ([0,.5,1,2] if noisy else [0]):
        a=src if sigma==0 else src+0.001*sigma*rng.normal(size=src.shape)
        for j in range(0,len(a),750):
            sl=slice(j,j+750);x=motion_features(a[sl],proj,phase)
            y=np.column_stack([(canon[sl]-dirs(a[sl])[:,MOVING]).reshape(len(x),-1),mat[sl]])
            if gram is None:gram=x.T@x;rhs=x.T@y
            else:gram+=x.T@x;rhs+=x.T@y
    w=np.linalg.solve(gram+0.01*np.eye(len(gram)),rhs)
    return dict(proj=proj,phase=phase,w=w,template_dirs=dirs(mean)[MOVING])


def predict_motion(src,model):
    y=motion_features(src,model['proj'],model['phase'])@model['w']
    a=dirs(src)[:,MOVING]+y[:,:30].reshape(len(y),10,3)
    return a,y[:,30:].reshape(len(y),10,3,3)


def assemble(motion,L,palm,diff):
    canon,rot=motion
    q=np.empty((len(canon),15,3));q[:,PALM]=palm
    q[:,MOVING]=unit(canon+np.einsum('nbij,bj->nbi',rot,diff))
    return reconstruct(q,np.broadcast_to(L,(len(q),15)))


def summary(pred,ref,subjects):
    err=(pred-ref)*1000
    mse=np.mean(err**2,axis=(1,2))
    return dict(rmse=float(np.sqrt(mse.mean())),mpjpe=float(np.linalg.norm(err,axis=-1).mean()),
        subject={str(s):float(np.sqrt(mse[subjects==s].mean())) for s in np.unique(subjects)},
        bone_mae=float(np.mean(np.abs(lengths(pred)-lengths(ref)))*1000))


def main(work,shadow):
    fold=work/'multi_robot_condition_pilot_20261030';protocol=json.loads((fold/'protocol.json').read_text())
    assert sha(work/'expansion/data.npz')==protocol['data_sha256'] and sha(fold/'common.npz')==protocol['common_sha256']
    d=dict(np.load(work/'expansion/data.npz'));c=dict(np.load(fold/'common.npz'))
    tr=d['usage']=='train';te=d['usage']=='test_unseen'
    assert tr.sum()==12025 and te.sum()==4053 and not set(d['subject'][tr])&set(d['subject'][te])
    mean=d['target_rest'][d['target_group']=='train'].mean(0)
    names=list(c['target_names']);hands=['inspire','ability','svh']
    rests={h:c['target_rest_m'][names.index(h)] for h in hands}
    rests['shadow'],sites=shadow_rest(shadow,mean)
    old=d['target_rest'][d['target_group']=='custom'][0]
    train=d['source'][tr];world=d['world_rotations'][tr]
    old_w=fit(train,pose_from_rot(world,mean))
    src=d['source'][te];subjects=d['subject'][te]
    noise=np.random.default_rng(20261210).normal(size=src.shape)
    inputs={s:src+0.001*s*noise for s in [0,.5,1,2]}
    results={};meta={'shadow_sha256':sha(shadow),'shadow_sites':sites,'splits':{},'protocol_sha256':sha(HERE/'protocol.txt')}
    caches={}
    for h,rest in rests.items():
        setting='all' if h=='shadow' else 'leave_'+h
        allowed=protocol['settings'][setting]['training_robots']
        assert h not in allowed and h not in protocol['settings'][setting]['validation_targets']
        bank=np.stack([old]+[rests[k] for k in allowed])
        kind,scores=select_palm(bank);L=lengths(rest);p=palm_from_length(L,bank,kind)
        meta['splits'][h]=dict(training_targets=['old_custom']+allowed,palm_rule=kind,inner_validation_mm=scores)
        ref=pose_from_rot(d['world_rotations'][te],rest);target=np.broadcast_to(rest,ref.shape)
        results[h]={}
        caches[h]=(ref,L,p,dirs(rest)[PALM],dirs(rest)[MOVING]-dirs(mean)[MOVING])
        for sigma,a in inputs.items():
            out=results[h][str(sigma)]={}
            for mode in ['geometry','length']:
                net=restore(fold/setting/(mode+'_best.npz'),mode)
                out['old_'+mode]=summary(infer(net,a,target,mode),ref,subjects)
            out['direction_geometry']=summary(direct(a,target,True),ref,subjects)
            out['previous_ridge']=summary(decode(a,rest,old_w),ref,subjects)
    for seed in [7,17,27]:
        for noisy in [False,True]:
            model=train_motion(train,world,mean,seed,noisy)
            if seed==7:
                np.savez_compressed(HERE/('motion_aug.npz' if noisy else 'motion_clean.npz'),**model)
            for sigma,a in inputs.items():
                motion=predict_motion(a,model)
                for h,(ref,L,p,p_known,diff) in caches.items():
                    for mode,palm,delta in [('length',p,np.zeros_like(diff)),('geometry',p_known,diff)]:
                        pred=assemble(motion,L,palm,delta)
                        out=results[h][str(sigma)].setdefault(('aug_' if noisy else 'clean_')+mode,{})
                        out[str(seed)]=summary(pred,ref,subjects)
    (HERE/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    (HERE/'metadata.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('shadow',type=Path)
    a=p.parse_args();main(a.work,a.shadow)
