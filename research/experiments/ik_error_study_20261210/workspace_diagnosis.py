"""Separate-site reachable-set relaxations inferred from URDF FK and checked on fresh probes.

Fits fixed sites, affine carriers and constant-radius orbits. When circle phase is
affine in actuators, intersect with the angle interval of the actual actuator box.
The relaxed calculation lets every site use its own optimal configuration.
"""
from run_study import setup, HERE
from replay import pose_from_rot
from common import FINGERS
import numpy as np
import json, argparse
from pathlib import Path


def learn(m):
    rng=np.random.default_rng(272)
    lo,hi=m.lo,m.hi
    U=rng.uniform(lo,hi,(768,len(lo)))
    poses=np.stack([m.forward(u)[0] for u in U])
    u0=(hi+lo)/2
    p0,_,jac=m.forward(u0,True)
    models=[]
    for j in range(16):
        pts=poses[:384,j];center=pts.mean(0)
        _,s,basis=np.linalg.svd(pts-center,full_matrices=False)
        basis=basis[s>1e-9].T
        rank=basis.shape[1]
        item=dict(center=center,B=basis,kind=('fixed' if rank==0 else 'affine'))
        if rank>=2:
            xy=(pts-center)@basis
            coeff=np.linalg.lstsq(np.c_[2*xy,np.ones(len(xy))],(xy**2).sum(1),rcond=None)[0]
            c=center+basis@coeff[:-1]
            rr=np.linalg.norm(pts-c,axis=1)
            if np.ptp(rr)<1e-10:
                item.update(kind='sphere',center=c,r=rr.mean())
                if rank==2:
                    x=(p0[j]-c)/rr.mean()
                    normal=np.cross(*basis.T)
                    y=np.cross(normal,x)
                    w=(y@jac[j])/rr.mean()
                    phi=(U-u0)@w
                    rec=c+rr.mean()*(np.cos(phi)[:,None]*x+np.sin(phi)[:,None]*y)
                    if np.abs(rec-poses[:,j]).max()<1e-9:
                        span=(hi-lo)@np.abs(w)/2.
                        item.update(kind='arc',x=x,y=y,half=min(span,np.pi))
        models.append(item)
    check=distance(poses[384:],models)
    assert np.max(check)<1e-8, np.max(check)
    return models,float(np.max(check)*1000)


def distance(target,models):
    out=[]
    for j,it in enumerate(models):
        v=target[:,j]-it['center']
        B=it['B'];coords=v@B
        orth=v-coords@B.T
        err=(orth**2).sum(1)
        if it['kind']=='sphere':
            err+=(np.linalg.norm(coords,axis=1)-it['r'])**2
        elif it['kind']=='arc':
            phi=np.clip(np.arctan2(v@it['y'],v@it['x']),-it['half'],it['half'])
            nearest=it['r']*(np.cos(phi)[:,None]*it['x']+np.sin(phi)[:,None]*it['y'])
            err=((v-nearest)**2).sum(1)
        out.append(np.sqrt(err))
    return np.array(out).T


def main():
    p=argparse.ArgumentParser()
    p.add_argument('hand');p.add_argument('work',type=Path);p.add_argument('--urdf',type=Path)
    a=p.parse_args();m,d,rest,C,_=setup(a.work,a.hand,a.urdf)
    models,probe=learn(m)
    ix=np.flatnonzero(d['usage']=='test_unseen')
    refs=pose_from_rot(d['world_rotations'][ix],rest)@C.T
    dist=distance(refs,models)*1000
    # Check independently on all 4,053 archived feasible FK poses as well.
    z=np.load(a.work/'multi_robot_ik_revalidation_matched_20261030'/a.hand/'reference.npz')
    np.testing.assert_array_equal(z['source_indices'],ix)
    archived=float(np.max(distance(z['prediction_robot_m'],models))*1000)
    assert archived<1e-5
    names=['wrist']+[f'{f}_{k}' for f in FINGERS for k in (1,2,3)]
    r={'fresh_fk_max_distance_mm':probe,'archived_fk_max_distance_mm':archived,
       'per_site_relaxation_coordinate_rmse_mm':float(np.sqrt(np.mean(dist**2)/3)),
       'sites':{n:{'model':it['kind'],'rank':it['B'].shape[1],
                   'orbit_deviation_3d_rms_mm':float(np.sqrt(np.mean(dist[:,j]**2))),
                   'half_arc_deg':float(np.degrees(it['half'])) if it['kind']=='arc' else None}
                for j,(n,it) in enumerate(zip(names,models))}}
    (HERE/'results'/f'orbit_{a.hand}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
