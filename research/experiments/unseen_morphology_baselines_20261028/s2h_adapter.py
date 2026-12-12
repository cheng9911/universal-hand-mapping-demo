"""Official ASRN interfaces. Keep native architecture and loss functions."""
import runtime
from human_model import *
import pickle, torch, yaml
from pytorch3d.transforms import axis_angle_to_quaternion, quaternion_to_axis_angle, matrix_to_quaternion, rotation_6d_to_matrix
from utils.armatures import MANOArmature
from model.tbs.tbs_net import TBSNet

ASSETS=runtime.WORK/'assets'


def make_armature(beta=None):
    with (ASSETS/'mano_finger_axis.pkl').open('rb') as f: axes=pickle.load(f)
    return MANOArmature(False,str(ASSETS/'models'),axes,shape=torch.zeros(1,10) if beta is None else beta)


def make_network():
    cfg=yaml.safe_load((runtime.WORK/'upstream/Semantics2Hands/config/ASRN.yaml').read_text())
    kwargs=cfg['model'].copy();kwargs.update(smplx_model_path=str(ASSETS/'models'),mano_axis_path=str(ASSETS/'mano_finger_axis.pkl'),is_rhand=False,optim_init=cfg['optim'])
    net=TBSNet(**kwargs)
    net.mano_armature=make_armature()
    return net


def encode(arm,beta,q):
    """Input q is the unified observation fit, never evaluation annotations."""
    arm.reset_shape(beta)
    n=len(q)
    aa=torch.cat([q.new_zeros(n,1,3),q.reshape(n,15,3),q.new_zeros(n,5,3)],dim=1)
    arm.hand_rotations=axis_angle_to_quaternion(aa[:,None,:, :])[...,arm.hand_j_ori_indices,:]
    rf,rp=arm.relative_tbs_coordinates()
    # Flat representation compatible with the upstream resolved tensor layout.
    return dict(shapes=beta,m_tbs=arm.m_tbs,bs_rotations=arm.bs_rotations[:,0],relative_finger_tbs=rf[:,0],relative_palm_tbs=rp[:,0])


def window_batch(z,indices):
    # All upstream loss interfaces put temporal dimension last.
    result={}
    for k in ['shapes','m_tbs','bs_rotations','relative_finger_tbs','relative_palm_tbs']:
        x=torch.from_numpy(z[k][indices]).float()
        result[k]=x.movedim(1,-1)
    return result


def decode_pose(net,b,target_beta,target_tbs):
    beta=target_beta[:,:,None].expand(-1,-1,b['m_tbs'].shape[-1])
    out=net.mano_forward(b,beta,target_tbs)
    quat=matrix_to_quaternion(rotation_6d_to_matrix(out))
    B,T=out.shape[:2]
    net.mano_armature.reset_shape(beta.permute(0,2,1).reshape(B*T,10))
    net.mano_armature.bs_rotations=quat.reshape(B*T,1,5,3,4)
    rotations=net.mano_armature.hand_rotations[...,net.mano_armature.hand_j_ori_in_arm,:]
    return quaternion_to_axis_angle(rotations[:,0,1:16]).reshape(B,T,45)


if __name__=='__main__':
    from common import dump,sha
    torch.set_num_threads(1)
    z=dict(np.load(runtime.WORK/'fits21.npz'));arm=make_armature();parts={}
    with torch.no_grad():
        for start in range(0,len(z['source_id']),64):
            b=torch.tensor(z['beta'][start:start+64],dtype=torch.float32)
            q=torch.tensor(z['q'][start:start+64],dtype=torch.float32)
            enc=encode(arm,b,q)
            for k,v in enc.items():parts.setdefault(k,[]).append(v.cpu().numpy())
            if start%2048==0: print('encoded',start,flush=True)
    fields={k:np.concatenate(v) for k,v in parts.items()}
    assert all(np.isfinite(v).all() for v in fields.values())
    path=runtime.WORK/'s2h_features.npz'
    if path.exists():raise FileExistsError(path)
    np.savez_compressed(path,source_id=z['source_id'],**fields)
    dump(runtime.WORK/'s2h_feature_provenance.json',dict(source='Unified observation fits, all splits kept separate by inherited source list',fit_sha256=sha(runtime.WORK/'fits21.npz'),feature_sha256=sha(path),axis_sha256=sha(ASSETS/'mano_finger_axis.pkl'),internal_landmarks='Preserve official S2H posed-mesh-regressed joint landmarks in ASM/loss; external outputs will use common MANO skeletal FK from predicted rotations',window='8 observed sequence frames; no assumed physical timestep',keys={k:list(v.shape) for k,v in fields.items()}))
    print('Encoded all',len(z['source_id']),flush=True)
