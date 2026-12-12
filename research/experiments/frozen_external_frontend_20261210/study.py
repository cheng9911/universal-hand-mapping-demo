"""Freeze selection on human train/validation data; evaluate distinct target rests offline."""
import argparse,json,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent; PRIOR=HERE.parent/'zero_shot_frontend_20261210'
sys.path.insert(0,str(PRIOR))
from inference import ZeroShotDecoder
from experiment import (MOVING,PALM,dirs,lengths,unit,pose_from_rot,P,reconstruct,frame,
                        shadow_rest,summary,infer,restore,sha,direct,motion_features,assemble,predict_motion)
FINGERS=['index','middle','pinky','ring','thumb']
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def data(work):
    path=work/'expansion/data.npz'
    assert sha(path)==json.loads((work/'multi_robot_condition_pilot_20261030/protocol.json').read_text())['data_sha256']
    d=dict(np.load(path));mean=d['target_rest'][d['target_group']=='train'].mean(0)
    return d,mean

def observed(raw,flags,mean):
    """Accept complete frames only. Return indices and centered, palm-aligned observations."""
    L=lengths(raw)
    use=flags.all(1)&np.isfinite(raw).all((1,2))&(L>.001).all(1)&(L<.25).all(1)
    ix=np.flatnonzero(use);v=raw[ix]-raw[ix,:1]
    palm=[1,4,7,10]
    A=unit(v[:,palm]);B=unit(mean[palm]-mean[0])
    u,s,vt=np.linalg.svd(A.transpose(0,2,1)@B)
    u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
    ok=s[:,1]>1e-6
    return ix[ok],(v@(u@vt))[ok]

def neutral(path):
    r=ET.parse(path);tree={};clipped={}
    for j in r.findall('joint'):
        T=np.eye(4);origin=j.find('origin');kind=j.get('type')
        if origin is not None:
            T[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            T[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
        assert kind in ('fixed','revolute','continuous') and j.find('mimic') is None
        lim=j.find('limit')
        q=0 if lim is None else np.clip(0,float(lim.get('lower','-inf')),float(lim.get('upper','inf')))
        if q:
            axis=unit(np.fromstring(j.find('axis').get('xyz'),sep=' '))
            T[:3,:3]=T[:3,:3]@Rotation.from_rotvec(q*axis).as_matrix();clipped[j.get('name')]=float(q)
        tree[j.find('child').get('link')]=(j.find('parent').get('link'),T)
    roots={l.get('name') for l in r.findall('link')}-set(tree);assert len(roots)==1
    def world(n):
        if n in roots:return np.eye(4)
        p,t=tree[n];return world(p)@t
    return {n:world(n)[:3,3] for n in set(tree)|roots},clipped

def targets(a,mean):
    out={};man={}
    for h,path in [('xhand',a.xhand),('wuji',a.wuji),('shadow',a.shadow)]:
        if h=='shadow':rest,sites=shadow_rest(path,mean);clipped={}
        else:
            pts,clipped=neutral(path)
            if h=='wuji':
                sites=['left_palm_link']+[f'left_finger{f}_link{k}' for f in (2,3,5,4,1) for k in (2,3,4)]
                xyz=np.stack([pts[n] for n in sites])
            else:
                # These ratios were derived from train-subject hands in cross_robot_custom/prepare.py.
                ratios=np.load(a.work/'cross_robot_custom_20261030/ability/geometry.npz')['virtual_marker_ratios']
                sites=['left_hand_link'];xyz=[pts[sites[0]]]
                for f,ratio in zip(['index','mid','pinky','ring','thumb'],ratios):
                    base='left_hand_'+f+('_rota' if f in ['thumb','index'] else '')
                    n1,n2,nt=base+'_link1',base+'_link2',base+'_tip'
                    sites.extend([n1,n2,dict(edge=[n2,nt],fraction=float(ratio))])
                    xyz.extend([pts[n1],pts[n2],pts[n2]+ratio*(pts[nt]-pts[n2])])
                xyz=np.array(xyz)
            xyz-=xyz[0].copy();rest=xyz@frame(xyz)@frame(mean).T
        assert lengths(rest).min()>.001
        out[h]=rest;man[h]=dict(sha256=sha(path),sites=sites,neutral_clipped_rad=clipped,rest_m=rest.tolist())
    return out,man

def synthetic_rests(mean):
    ds=dirs(mean);out=[mean]
    for sign in [-1,1]:
        dd=ds.copy()
        a=np.roll(np.eye(3),1,axis=0)[np.arange(len(MOVING))%3]
        dd[MOVING]=Rotation.from_rotvec(sign*np.deg2rad(30)*a).apply(dd[MOVING])
        out.append(reconstruct(dd,lengths(mean)))
    return out

def fit_adapter(d,mean):
    m=dict(np.load(PRIOR/'motion_aug.npz'));w0=m['w']
    subsets={};indices={}
    for split in ['train','validation']:
        full=np.flatnonzero(d['usage']==split);sel,x=observed(d['raw_world'][full],d['raw_joint_valid'][full],mean)
        ix=full[sel];subsets[split]=(x,d['world_rotations'][ix]);indices[split]=ix
    x,world=subsets['train'];X=motion_features(x,m['proj'],m['phase'])
    y=np.column_stack([(dirs(pose_from_rot(world,mean))[:,MOVING]-dirs(x)[:,MOVING]).reshape(len(x),30),
                       world[:,P[1:][MOVING]].reshape(len(x),90)])
    G=X.T@X;rhs=X.T@(y-X@w0)
    x,world=subsets['validation'];assert set(d['subject'][indices['validation']])=={9}
    candidates={};best=float('inf');selected=None
    for c in ['unchanged',.1,1,10,100]:
        m['w']=w0 if c=='unchanged' else w0+np.linalg.solve(G+c*np.eye(len(G)),rhs)
        motion=predict_motion(x,m);errs=[]
        for rest in synthetic_rests(mean):
            pred=assemble(motion,lengths(rest),dirs(rest)[PALM],dirs(rest)[MOVING]-m['template_dirs'])
            errs.append(float(1000*np.sqrt(np.mean((pred-pose_from_rot(world,rest))**2))))
        sc=float(np.mean(errs));candidates[str(c)]=sc
        if sc<best:best=sc;selected=str(c);wg=m['w'].copy()
    m['w']=wg;np.savez_compressed(HERE/'motion_observed.npz',**m)
    np.savez_compressed(HERE/'fit_indices.npz',**indices)
    return dict(selected=selected,validation_rmse=candidates,n={k:len(v) for k,v in indices.items()})

def freeze(a):
    d,mean=data(a.work)
    _,man=targets(a,mean); selection=fit_adapter(d,mean)
    files=[HERE/'protocol.txt',Path(__file__),PRIOR/'inference.py',PRIOR/'experiment.py',
           PRIOR/'motion_clean.npz',PRIOR/'motion_aug.npz',HERE/'motion_observed.npz',HERE/'fit_indices.npz',
           a.work/'multi_robot_condition_pilot_20261030/all/geometry_best.npz']
    write(HERE/'freeze.json',{'hashes':{str(p):sha(p) for p in files},'targets':man,'adapter':selection})
    print(selection)

def score(a):
    frozen=json.loads((HERE/'freeze.json').read_text());assert all(sha(Path(k))==v for k,v in frozen['hashes'].items())
    d,mean=data(a.work);rests,man=targets(a,mean);assert man==frozen['targets']
    ix=np.flatnonzero(d['usage']=='test_unseen');assert len(ix)==4053
    used=np.load(HERE/'fit_indices.npz')
    assert not set(d['subject'][ix]) & set(d['subject'][np.r_[used['train'],used['validation']]])
    sel,obs=observed(d['raw_world'][ix],d['raw_joint_valid'][ix],mean);ok=ix[sel]
    original=d['source'][ok];i,x=observed(original,np.ones(original.shape[:2],bool),mean);assert np.array_equal(i,np.arange(len(ok)))
    folds={'ideal':(ix,d['source'][ix]),'ideal_same_frames':(ok,original),
           'palm_aligned_ideal':(ok,x),'annotation':(ok,obs)}
    net=restore(a.work/'multi_robot_condition_pilot_20261030/all/geometry_best.npz','geometry')
    decs={k:ZeroShotDecoder(p) for k,p in [('frozen_clean',PRIOR/'motion_clean.npz'),('frozen_aug',PRIOR/'motion_aug.npz'),('human_adapter',HERE/'motion_observed.npz')]}
    r={};diff=obs-x
    for key,(ids,src) in folds.items():
        r[key]={}
        for hand,rest in rests.items():
            target=np.broadcast_to(rest,src.shape);ref=pose_from_rot(d['world_rotations'][ids],rest)
            predictions={'old_geometry':infer(net,src,target,'geometry'),'analytical':direct(src,target,True)}
            predictions.update({k:dec.geometry(src,rest) for k,dec in decs.items()})
            r[key][hand]={}
            for k,pred in predictions.items():
                scores=summary(pred,ref,d['subject'][ids])
                scores['frame_mpjpe_p95_mm']=float(np.quantile(np.linalg.norm(pred-ref,axis=-1).mean(1)*1000,.95))
                scores['finger_mpjpe_mm']=dict(zip(FINGERS,np.linalg.norm(pred[:,1:]-ref[:,1:],axis=-1).reshape(-1,5,3).mean((0,2))*1000))
                r[key][hand][k]=scores
    write(HERE/'results.json',r)
    write(HERE/'coverage.json',dict(total=len(ix),accepted=len(ok),valid16=int(d['raw_joint_valid'][ix].all(1).sum()),
            by_subject={str(s):[int((d['subject'][ok]==s).sum()),int((d['subject'][ix]==s).sum())] for s in np.unique(d['subject'][ix])},
            input_annotated_vs_aligned_fk_rmse_mm=float(np.sqrt(np.mean(diff**2))*1000)))
    np.savez_compressed(HERE/'test_indices.npz',ideal=ix,annotation=ok)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','score'])
    for n in ['work','xhand','wuji','shadow']:p.add_argument(n,type=Path)
    a=p.parse_args();(freeze if a.stage=='freeze' else score)(a)
