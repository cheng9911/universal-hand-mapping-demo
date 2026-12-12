"""User-approved 21-point extension of the unchanged historical human Custom."""
from human_model import *
from common import dump,sha,pose_from_rot
import json
WORK=ROOT/'work/unseen_morphology_baselines_20261028'


def custom_model():
    geo=np.load(WORK/'target_geometry.npz');i=int(np.flatnonzero(geo['groups']=='custom')[0]);rest=geo['rest_m'][i]
    proposal=json.loads((WORK/'custom_tip_geometry_proposal.json').read_text())
    lengths=np.array([v['distal_extension_mm']/1000 for v in proposal['robot_landmarks']])
    direction=rest[TIP_PARENTS]-rest[P[TIP_PARENTS]]
    direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    tips=rest[TIP_PARENTS]+direction*lengths[:,None]
    weights=np.zeros((5,16));weights[np.arange(5),TIP_PARENTS]=1.
    return HumanModel(rest,tips,np.zeros((5,3,135)),weights)


def verify():
    model=custom_model();d=dict(np.load(ROOT/'work/expansion/data.npz'));errors=[];jacerrors=[]
    for i in np.flatnonzero(d['split']=='train')[::600]:
        q=d['theta'][i,1:].reshape(45);points,world,jac,_=model.forward(q,True)
        expected=pose_from_rot(d['world_rotations'][i:i+1],model.rest)[0]
        tips=expected[TIP_PARENTS]+np.einsum('jab,jb->ja',world[TIP_PARENTS],model.tips-model.rest[TIP_PARENTS])
        errors.append(float(abs(points-np.concatenate([expected,tips])).max()))
        for j in [0,7,20,37,44]:
            v=np.zeros(45);v[j]=1e-6
            fd=(model.forward(q+v)[0]-model.forward(q-v)[0])/2e-6
            jacerrors.append(float(abs(fd-jac[:,:,j]).max()))
    assert max(errors)<1e-12 and max(jacerrors)<1e-7
    p=WORK/'custom21_geometry.npz'
    if not p.exists():np.savez_compressed(p,rest16=model.rest,rest_tips=model.tips,weights=model.weights,pose_dirs=model.pose_dirs)
    dump(WORK/'custom21_verification.json',dict(user_approved=True,proposal_sha256=sha(WORK/'custom_tip_geometry_proposal.json'),
        model_sha256=sha(p),max_fk_error_m=max(errors),max_jacobian_error_m_per_rad=max(jacerrors),
        definition='Historical human16 rest and full human SO(3) unchanged; five rigid terminal markers with URDF-mesh-derived lengths. Not native MANO beta/mesh.'))
    print('Approved Custom21 verified',max(errors),max(jacerrors))


if __name__=='__main__':verify()
