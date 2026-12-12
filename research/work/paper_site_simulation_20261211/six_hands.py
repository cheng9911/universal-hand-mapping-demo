"""Prepare mesh transforms keyed by archived sources, with independent visualization IK on the unseen hands."""
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from motion import ARCHIVE, ROOT, RobotMotion, P, frame, sha
from layout_plan import selected_rows

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/cross_robot_custom_20261030'))
from urdf_model import Model
sys.path.insert(0,str(ROOT/'experiments/zero_shot_frontend_20261210'))
from inference import ZeroShotDecoder

TRAINED = ('linker','inspire','ability','svh')
EXTERNAL = ('xhand','wuji')
LABELS = {'linker':'LinkerHand L20','inspire':'Inspire','ability':'Ability','svh':'SCHUNK SVH','xhand':'XHand','wuji':'Wuji'}
EXTERNAL_PATHS = {
    'xhand':Path('/home/rocos/sia/dexscrew/assets/xhand_left/urdf/xhand_left.urdf'),
    'wuji':ARCHIVE/'continuous_external_v141_43_20261116/upstream/toporetarget/toporetarget/assets/wuji-description/hand/body/urdf/left.urdf',
}

class NovelHand:
    def __init__(self, key, frozen, mean):
        self.path=EXTERNAL_PATHS[key]
        self.tree=ET.parse(self.path).getroot()
        assert sha(self.path)==frozen['sha256']
        self.rest=np.array(frozen['rest_m'])
        self.model=Model(self.path)
        self.sites=[]
        for entry in frozen['sites']:
            if isinstance(entry,str):
                self.sites.append({'link':entry,'offset':[0.,0.,0.]})
            else:
                link,tip=entry['edge']
                joint=self.model.joints[self.model.child[tip]]
                assert joint['parent']==link and joint['type']=='fixed'
                self.sites.append({'link':link,'offset':np.array(joint['origin_xyz'])*entry['fraction']})
        self.model.set_sites(self.sites)
        native,q=self.model.forward(self.model.zero)
        assert np.allclose(native[0],0)
        self.c=frame(native)@frame(mean).T
        np.testing.assert_allclose(native@self.c,self.rest,atol=1e-11,rtol=0)
        self.to_human=np.eye(4)
        self.to_human[:3,:3]=self.c.T
        self.dof=len(self.model.active)

    def fit(self, canonical_targets):
        m=self.model
        q=np.empty((len(canonical_targets), m.n))
        reached=np.empty_like(canonical_targets)
        controls=np.empty((len(q),len(m.active)))
        success=[]
        prev=None
        margin=.01*(m.hi-m.lo)
        lower=m.lo+margin
        upper=m.hi-margin
        targets=canonical_targets @ self.c.T
        for i,t in enumerate(targets):
            target_edges=t[1:]-t[P[1:]]
            def residual(u):
                p,_,jac=m.forward(u,True)
                value=np.r_[(p-t).ravel(),(p[1:]-p[P[1:]]-target_edges).ravel()]
                j=np.concatenate([jac,jac[1:]-jac[P[1:]]],axis=0).reshape(-1,len(u))
                return value,j
            candidates=[m.zero, m.lo+.35*(m.hi-m.lo)]
            if prev is not None:
                candidates.insert(0,prev)
            solves=[
                least_squares(lambda v:residual(v)[0],np.clip(u,lower,upper),jac=lambda v:residual(v)[1],
                    bounds=(m.lo,m.hi),max_nfev=80,ftol=1e-7,xtol=1e-7,gtol=1e-8,x_scale='jac')
                for u in candidates]
            def objective(result):
                change=0 if prev is None else 1e-6*np.sum((result.x-prev)**2)
                return float(2*result.cost + change)
            chosen=min(solves,key=objective)
            prev=chosen.x
            controls[i]=prev
            reached[i],q[i]=m.forward(prev)
            success.append(bool(chosen.success))
        limit=float(max((m.full_lo-q).max(),(q-m.full_hi).max(),0))
        mimic=float(np.max(np.abs(q-(controls @ m.A.T + m.b))))
        assert limit<1e-9 and mimic<1e-10
        assert np.isfinite(q).all() and np.isfinite(reached).all()
        transforms={m.root:np.broadcast_to(np.eye(4),(len(q),4,4)).copy()}
        from scipy.spatial.transform import Rotation
        for j in m.order:
            local=np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
            local[:,:3,3]=m.xyz[j]
            local[:,:3,:3]=m.rot[j]@Rotation.from_rotvec(q[:,j,None]*m.axes[j]).as_matrix() if m.movable[j] else m.rot[j]
            joint=m.joints[j]
            transforms[joint['child']]=transforms[joint['parent']]@local
        independent=np.stack([(transforms[s['link']]@np.r_[s['offset'],1])[:,:3] for s in self.sites],axis=1)
        assert np.max(np.abs(independent-reached))<1e-10
        return transforms,reached@self.c,dict(limit_violation_rad=limit,coupling_error_rad=mimic,
            converged_frames=int(sum(success)),total_frames=len(q),
            visualization_ik_tracking_rmse_mm=float(1000*np.sqrt(np.mean((reached-targets)**2))))

def prepare(where):
    source_file=ARCHIVE/'expansion/data.npz'
    data=dict(np.load(source_file))
    mean=data['target_rest'][data['target_group']=='train'].mean(0)
    rroot=ARCHIVE/'multi_robot_ik_revalidation_matched_20261030'
    protocol=json.loads((rroot/'protocol.json').read_text())
    source_hash=sha(source_file)
    assert source_hash==protocol['data_sha256']
    frozen=json.loads((ROOT/'experiments/frozen_external_frontend_20261210/freeze.json').read_text())
    model_path=ROOT/'experiments/zero_shot_frontend_20261210/motion_clean.npz'
    matched_hash=[h for n,h in frozen['hashes'].items() if Path(n).name==model_path.name]
    assert matched_hash==[sha(model_path)]
    decoder=ZeroShotDecoder(model_path)
    hands={h:RobotMotion(h,protocol) for h in TRAINED}
    hands.update({h:NovelHand(h,frozen['targets'][h],mean) for h in EXTERNAL})
    clips=[]
    evidence={}
    for name,subject,sequence,ix in selected_rows(data):
        n=len(ix)
        motions={}
        audit={}
        for h in TRAINED:
            robot=hands[h]
            j=np.searchsorted(robot.archive['source_indices'],ix)
            np.testing.assert_array_equal(robot.archive['source_indices'][j],ix)
            q=robot.archive['q_full'][j]
            trans=robot.poses(q)
            mapped=np.stack([(trans[link]@np.r_[offset,1])[:,:3] for link,offset in robot.sites],axis=1)
            err=float(np.max(abs(mapped-robot.archive['prediction_robot_m'][j])))
            assert err<1e-9
            limit=float(max(robot.archive['full_limit_violation_rad'][j].max(),0))
            assert limit<1e-9
            motions[h]=trans,mapped@robot.c
            audit[h]={'source':'length_7 archived bounded IK','max_archive_fk_delta_m':err,
                'max_limit_violation_rad':limit,'archive_sha256':robot.archive_hash}
        for h in EXTERNAL:
            robot=hands[h]
            target=decoder.geometry(data['source'][ix],robot.rest)
            transforms,points,a=robot.fit(target)
            motions[h]=(transforms,points)
            audit[h]={'source':'frozen geometry-conditioned decoder + visualization IK',**a}
        frame_ids=data['frame'][ix].tolist()
        clips.append((name,subject,sequence,ix,frame_ids,motions))
        evidence[name]=dict(subject=int(subject),sequence=sequence,frames=frame_ids,hands=audit)
        print(name,n,{h:round(audit[h]['visualization_ik_tracking_rmse_mm'],2) for h in EXTERNAL},flush=True)
    where.write_text(json.dumps({'dataset_sha256':source_hash,'zero_shot_checkpoint_sha256':sha(model_path),
          'scope':'Kinematic visualization using exactly matched source frames. The new IK stage is for visualization and was not the paper zero-shot metric.',
          'clips':evidence},indent=2)+'\n')
    return data,frame(mean),hands,clips

if __name__=='__main__': prepare(HERE/'matrix_motion_provenance.json')
