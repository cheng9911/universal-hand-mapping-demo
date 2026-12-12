"""Author auxiliary data, with an explicit right-to-left coordinate adapter."""
import runtime
import sys
sys.path.insert(0,str(runtime.ROOT/'experiments/shared_motion_expansion'))
import numpy as np
import torch,json,argparse
from utils.armature_config import config_mixamo_armature
from utils.armatures import MixamoArmature
from pytorch3d.transforms import quaternion_to_matrix,matrix_to_quaternion
from common import dump,sha


def mirror_motion(x,verify=False):
    x=np.asarray(x,dtype=np.float32);n=len(x)
    offsets=torch.from_numpy(x[0,:63].reshape(1,21,3).copy())
    tbs=torch.from_numpy(x[0,63:243].reshape(1,5,4,3,3).copy())
    quat=torch.from_numpy(x[:,243:327].reshape(1,n,21,4).copy())
    S=torch.diag(torch.tensor([-1.,1.,1.]));D=torch.diag(torch.tensor([1.,-1.,1.]))
    left_offsets=offsets@S
    # Twist follows the reflected bone; bend is an axial vector. Splay follows
    # their cross product. This produces a proper rotation frame (det=+1).
    left_tbs=S@tbs@D
    left_quat=matrix_to_quaternion(S@quaternion_to_matrix(quat)@S)
    arm=MixamoArmature(False,left_tbs.transpose(-1,-2),None,left_offsets)
    arm.hand_rotations=left_quat
    rf,rp=arm.relative_tbs_coordinates();bs=arm.bs_rotations
    fields=[left_offsets.expand(n,-1,-1),left_tbs.expand(n,-1,-1,-1,-1),left_quat[0],bs[0],rf[0],rp[0]]
    packed=np.concatenate([a.reshape(n,-1).numpy() for a in fields],axis=1)
    assert packed.shape==(n,2127) and np.isfinite(packed).all()
    report={}
    if verify:
        right=MixamoArmature(True,tbs.transpose(-1,-2),None,offsets);right.hand_rotations=quat
        rr,rp0=right.relative_tbs_coordinates()
        report=dict(fk_reflection_max=float((arm.joints-right.joints@S).abs().max()),
                    rf_reflection_max=float((rf-rr@D).abs().max()),
                    rp_reflection_max=float((rp-rp0@D).abs().max()),
                    author_rf_reconstruction_max=float((rr[0]-torch.from_numpy(x[:,387:1587].reshape(n,20,20,3))).abs().max()),
                    author_rp_reconstruction_max=float((rp0[0]-torch.from_numpy(x[:,1587:].reshape(n,20,9,3))).abs().max()),
                    frame_orthogonality_max=float((left_tbs.transpose(-1,-2)@left_tbs-torch.eye(3)).abs().max()))
        assert report['fk_reflection_max']<1e-4
        assert max(report[k] for k in report if k!='fk_reflection_max')<1e-4,report
    return packed,report


def prepare(roles,output):
    config_mixamo_armature();torch.set_num_threads(1);windows=[];reports={}
    for role in roles:
        path=runtime.WORK/f'official_mixhand/{role}.npy';motions=np.load(path,allow_pickle=True)
        counts=[];verified=[]
        with torch.no_grad():
            for j,motion in enumerate(motions):
                # Preserve native Mixamo stride 12, native window 8 / stride 4.
                source=np.asarray(motion,dtype=np.float32)[::12]
                converted,report=mirror_motion(source,verify=j==0)
                if report:verified.append(report)
                count=0
                for start in range(0,len(converted)-7,4):windows.append(converted[start:start+8].T);count+=1
                counts.append(dict(sequence=j,original_frames=len(motion),subsampled_frames=len(source),windows=count))
        reports[role]=dict(sha256=sha(path),sequences=counts,verification=verified)
    data=np.stack(windows).astype('float32');out=runtime.WORK/'s2h_native_data';out.mkdir(exist_ok=True)
    np.save(out/output,data)
    dump(out/(output+'.json'),dict(roles=reports,output_shape=list(data.shape),output_sha256=sha(out/output),
        coordinate_adapter='S=diag(-1,1,1), offset=S offset, R=S R S, TBS=S TBS diag(1,-1,1); native armature recomputes every feature',
        units='Author offset units retained internally; all native semantic features and decoder offsets are length-normalized',
        temporal='Author auxiliary stride12 retained; no invented timebase for our MANO captures'))
    print('Prepared',output,data.shape,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--roles',default='Aj,BigVegas,Kaya');ap.add_argument('--output',default='mixamo_train_left_windows.npy');a=ap.parse_args()
    prepare(a.roles.split(','),a.output)
