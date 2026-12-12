"""Conservative per-site positional lower bounds from bounded URDF FK.

Every feasible active angle lies within half a grid interval in each driver.
A triangle-inequality bound on segment radii bounds site displacement in that cell.
Each site may choose a different configuration (a relaxation of the full IK).
"""
from workspace_diagnosis import setup, pose_from_rot, HERE, FINGERS
import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import argparse,json


def chain_info(m,j,linker):
    if linker:
        f=m.forward
        end=f.n if j==0 else f.base_indices[j-1]
        offset=np.zeros(3)
        parent,xyz,R0,axes=f.parent,f.xyz,f.static_R,f.axes
        movable=np.ones(len(parent),bool)
    else:
        end=m.site_idx[j];offset=m.offset[j]
        parent,xyz,R0,axes,movable=m.parent,m.xyz,m.rot,m.axes,m.movable
    chain=[];r=np.linalg.norm(offset);L=np.zeros(len(m.lo))
    while end!=len(parent):
        chain.append(end)
        if movable[end]:L+=r*np.abs(m.A[end])
        r+=np.linalg.norm(xyz[end]);end=parent[end]
    return chain[::-1],L,offset,xyz,R0,axes,movable


def batched(U,m,info):
    chain,_,offset,xyz,R0,axes,movable=info
    R=np.broadcast_to(np.eye(3),(len(U),3,3));p=np.zeros((len(U),3))
    for k in chain:
        p+=R@xyz[k]; R=R@R0[k]
        if movable[k]:
            a=axes[k]/np.linalg.norm(axes[k]);x,y,z=a
            skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            q=(U@m.A[k]+m.b[k])[:,None,None]
            rr=np.cos(q)*np.eye(3)+(1-np.cos(q))*np.outer(a,a)+np.sin(q)*skew
            R=R@rr
    return p+R@offset


def run(h,work,urdf):
    m,d,rest,C,_=setup(work,h,urdf)
    rng=np.random.default_rng(1210)
    U=rng.uniform(m.lo,m.hi,(32,len(m.lo)))
    actual=np.stack([m.forward(u)[0] for u in U])
    ix=np.flatnonzero(d['usage']=='test_unseen')
    ref=pose_from_rot(d['world_rotations'][ix],rest)@C.T
    site=[]; lower=[];names=['wrist']+[f'{f}_{n}' for f in FINGERS for n in (1,2,3)]
    for j in range(16):
        info=chain_info(m,j,h=='linker');L=info[1];ids=np.flatnonzero(L>0)
        np.testing.assert_allclose(batched(U,m,info),actual[:,j],atol=1e-10,rtol=0)
        n={0:1,1:721,2:161,3:57,4:21}.get(len(ids),0)
        if n==0:
            bound=np.zeros(len(ix));gap=None
        else:
            if len(ids):
                axes=[np.linspace(m.lo[i],m.hi[i],n) for i in ids]
                grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,len(ids))
                gap=float(L[ids]@(m.hi-m.lo)[ids]/(2*(n-1)))
            else:
                grid=np.empty((1,0));gap=0.
            pts=[]
            for chunk in np.array_split(grid,max(1,int(np.ceil(len(grid)/8192)))):
                z=np.tile((m.lo+m.hi)/2,(len(chunk),1));z[:,ids]=chunk
                pts.append(batched(z,m,info))
            tree=cKDTree(np.concatenate(pts))
            # source-independent geometric certificate with small numerical slack
            bound=np.maximum(0,tree.query(ref[:,j])[0]-gap-1e-9)
            assert np.max(tree.query(actual[:,j])[0])<=gap+1e-8
        site.append(dict(name=names[j],drivers=len(ids),samples_per_driver=n,
                         cell_radius_bound_mm=None if gap is None else gap*1000,
                         minimum_3d_rms_mm=float(1000*np.sqrt(np.mean(bound**2)))))
        lower.append(bound)
    r=dict(hand=h,n=len(ix),lower_bound_coordinate_rmse_mm=float(1000*np.sqrt(np.mean(np.array(lower)**2)/3)),sites=site)
    (HERE/'results'/f'grid_{h}.json').write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hand');p.add_argument('work',type=Path);p.add_argument('--urdf',type=Path)
    a=p.parse_args();run(a.hand,a.work,a.urdf)
