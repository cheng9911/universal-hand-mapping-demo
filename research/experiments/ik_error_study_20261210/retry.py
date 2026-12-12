"""Post-hoc convergence check, same 4,053 frames and physical constraints."""
import argparse,json
from pathlib import Path
import numpy as np
from run_study import setup,HERE,pose_from_rot,solve_position,profile


def main():
    p=argparse.ArgumentParser();p.add_argument('hand');p.add_argument('work',type=Path);p.add_argument('--urdf',type=Path)
    a=p.parse_args();m,d,rest,C,predict=setup(a.work,a.hand,a.urdf)
    ix=np.flatnonzero(d['usage']=='test_unseen')
    targets=predict(d['source'][ix])@C.T
    ref=pose_from_rot(d['world_rotations'][ix],rest)@C.T
    pts=[];records=[];viol=0.;aff=0.;failed=0;total=0
    for i,t in enumerate(targets):
        u,q,x,st=solve_position(m,t,retry_nfev=80)
        pts.append(x);failed+=int(not st['success']);total+=st['nfev']
        viol=max(viol,float(np.max(m.full_lo-q)),float(np.max(q-m.full_hi)))
        aff=max(aff,float(np.max(np.abs(q-m.A@u-m.b))))
        if st['retried']:
            records.append({'source_index':int(ix[i]),'success':bool(st['success']),'nfev':int(st['nfev'])})
    r=profile(np.array(pts),ref)
    r.update(retried_frames=records,failed=failed,mean_nfev=total/len(ix),full_limit_violation_rad=viol,affine_error_rad=aff)
    (HERE/'results'/f'retry_{a.hand}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
