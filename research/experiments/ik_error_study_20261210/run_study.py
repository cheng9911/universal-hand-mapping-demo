"""Offline paired IK evaluation. No hardware interfaces."""
import argparse
import copy
import json
import sys
from pathlib import Path
import numpy as np
from position_ik import solve_position
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/holdout_audit_20261210'))
from replay import fit, decode, restore, infer, pose_from_rot, profile, sha
sys.path.insert(0,str(ROOT/'experiments/cross_robot_custom_20261030'))
from prepare import Model, sites_for, PATHS
from robot import Robot
from common import P, FINGERS


def setup(work, hand, urdf):
    d = dict(np.load(work/'expansion/data.npz'))
    protocol=json.loads((work/'multi_robot_condition_pilot_20261030/protocol.json').read_text())
    assert sha(work/'expansion/data.npz')==protocol['data_sha256']
    if hand=='linker':
        m=Robot()
        rest=d['target_rest'][d['target_group']=='custom'][0]
        C=d['human_to_robot']
        net=restore(work/'multi_robot_condition_training_20261030/seed7/geometry_best.npz','geometry')
        def predict(src):
            return infer(net,src,np.broadcast_to(rest,(len(src),16,3)),'geometry')
    else:
        folder=work/'cross_robot_custom_20261030'/hand
        cfg=json.loads((folder/'protocol.json').read_text())
        path=urdf or PATHS[hand]
        assert sha(path)==cfg['urdf_sha256'] and sha(folder/'geometry.npz')==cfg['geometry_sha256']
        g=dict(np.load(folder/'geometry.npz'))
        m=Model(path)
        m.set_sites(sites_for(hand,m,g['virtual_marker_ratios'],cfg['virtual_markers_authorized']))
        rest,C=g['custom_rest_m'],g['human_to_robot']
        tr=d['usage']=='train'
        mean=d['target_rest'][d['target_group']=='train'].mean(0)
        w=fit(d['source'][tr],pose_from_rot(d['world_rotations'][tr],mean))
        def predict(src):
            return decode(src,rest,w)
    return m,d,rest,C,predict


def collect(m, targets, refs, mode, start=None, budget=40):
    points=[]; us=[]; failed=0; calls=[]; violation=0.; mimic=0.
    for i,t in enumerate(targets):
        if mode=='hybrid':
            u,q,p,st=m.solve(t)
        else:
            u,q,p,st=solve_position(m,t,initial=None if start is None else start[i],max_nfev=budget)
        failed+=int(not st['success']);calls.append(st['nfev'])
        violation=max(violation,float(np.max(m.full_lo-q)),float(np.max(q-m.full_hi)))
        mimic=max(mimic,float(np.max(np.abs(q-m.A@u-m.b))))
        points.append(p);us.append(u)
    points=np.array(points);us=np.array(us)
    e=(points-refs)*1000;edge=e[:,1:]-e[:,P[1:]]
    # Angle after normalizing each edge (different metric from vector RMSE).
    a=points[:,1:]-points[:,P[1:]];b=refs[:,1:]-refs[:,P[1:]]
    cos=np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    r=profile(points,refs)
    r.update(vector_coordinate_rmse_mm=float(np.sqrt(np.mean(edge**2))),
        bone_angle_deg=float(np.rad2deg(np.arccos(np.clip(cos,-1,1))).mean()),
        failed=failed,mean_nfev=float(np.mean(calls)),full_limit_violation_rad=violation,
        affine_error_rad=mimic,active_bound_pct=dict(zip(m.active,(np.minimum(us-m.lo,m.hi-us)<1e-5).mean(0)*100)))
    return points,us,r


def metrics_pair(a,b,ref,sub):
    e1=np.mean(((a-ref)*1000)**2,(1,2));e2=np.mean(((b-ref)*1000)**2,(1,2))
    return {'fraction_frames_improved':float((e2<e1).mean()),
        'by_subject_old_new':{str(s):[float(np.sqrt(e[sub==s].mean())) for e in [e1,e2]] for s in np.unique(sub)}}


def evaluate(args):
    m,d,rest,C,predict=setup(args.work,args.hand,args.urdf)
    allix=np.flatnonzero(d['usage']==('validation' if args.stage=='validation' else 'test_unseen'))
    if args.stage=='validation':
        ix=allix[np.linspace(0,len(allix)-1,96,dtype=int)]
    else:
        ix=allix; assert len(ix)==4053
    ref=pose_from_rot(d['world_rotations'][ix],rest)@C.T
    pred=predict(d['source'][ix])@C.T
    res={'hand':args.hand,'stage':args.stage,'n':len(ix),'subject_ids':np.unique(d['subject'][ix]).tolist()}
    old,_,res['hybrid']=collect(m,pred,ref,'hybrid')
    new,us,res['position']=collect(m,pred,ref,'position')
    res['paired']=metrics_pair(old,new,ref,d['subject'][ix])
    if args.stage=='validation':
        # Reachable control on held-out synthetic robot configurations.
        rng=np.random.default_rng(721)
        reach=np.stack([m.forward(x)[0] for x in rng.uniform(m.lo,m.hi,(32,len(m.lo)))])
        res['reachable']=collect(m,reach,reach,'position')[2]
        mid=np.tile((m.lo+m.hi)/2,(len(ix),1))
        p2,_,res['midpoint_120']=collect(m,pred,ref,'position',mid,120)
        res['best_of_two_rmse']=float(np.sqrt(np.mean((np.where(
            (np.sum((p2-pred)**2,(1,2))<np.sum((new-pred)**2,(1,2)))[:,None,None],
            p2,new)-ref)**2))*1000)
        # Ideal input for diagnostics. Counterfactual fits are for explanation only.
        p,u,res['ideal_position']=collect(m,ref,ref,'position',None,120)
        if args.hand!='linker':
            counter=copy.copy(m)
            free=np.flatnonzero(m.movable & (m.full_hi-m.full_lo>1e-12))
            counter.A=np.eye(len(m.full_lo))[:,free]
            counter.b=np.zeros(len(m.full_lo))
            locked=m.movable & (m.full_hi-m.full_lo<=1e-12)
            counter.b[locked]=m.full_lo[locked]
            counter.lo=m.full_lo[free];counter.hi=m.full_hi[free]
            counter.active=[m.joints[i]['name'] for i in free]
            st=(u@m.A.T+m.b)[:,free]
            pp,uu,res['ideal_independent_bounded']=collect(counter,ref,ref,'position',np.clip(st,counter.lo,counter.hi),120)
            counter=copy.copy(counter)
            counter.lo=np.minimum(counter.lo,-2*np.pi);counter.hi=np.maximum(counter.hi,2*np.pi)
            _,_,res['ideal_independent_wide']=collect(counter,ref,ref,'position',uu,120)
    else:
        history=args.work/'multi_robot_ik_revalidation_matched_20261030'/args.hand
        zz=np.load(history/'reference.npz')
        np.testing.assert_array_equal(zz['source_indices'],ix)
        np.testing.assert_allclose(zz['reference_robot_m'],ref,atol=1e-10)
        _,_,res['ideal_position']=collect(m,ref,ref,'position')
        res['ideal_hybrid_archived']=profile(zz['prediction_robot_m'],ref)
        if args.hand=='linker':
            z=np.load(history/'geometry_7.npz')
            np.testing.assert_allclose(z['target_robot_m'],pred,atol=1e-9)
    return res


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['validation','test'])
    parser.add_argument('hand',choices=['linker','inspire','ability','svh'])
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--urdf',type=Path)
    args=parser.parse_args()
    result=evaluate(args)
    out=HERE/'results'/f'{args.stage}_{args.hand}.json'
    out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
