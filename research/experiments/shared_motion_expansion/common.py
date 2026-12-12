"""Isolated experiment conventions. All skeleton coordinates are metres."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
from mapping_utils import load_mano, ManoUnpickler, mano_rest_joints
from train_shared_human_motion import MLP
OUT = ROOT/'work/expansion'
P = np.array([0,0,1,2,0,4,5,0,7,8,0,10,11,0,13,14])
E = np.array([[P[j],j] for j in range(1,16)])
DISTAL = [3,6,9,12,15]
FINGERS = ['index','middle','pinky','ring','thumb']

def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def load_corrected():
    path=ROOT/'mano_v1_2/models/MANO_LEFT.pkl'
    m=load_mano(path)
    with path.open('rb') as f:r=ManoUnpickler(f,encoding='latin1').load()
    m['mean']=np.asarray(r['hands_mean']).reshape(15,3)
    # Audited against original MANO_RIGHT; discrepancy=0.0003668262320637405 < 1.
    # Official InterHand correction, applied in memory, historical asset untouched.
    m['shapedirs']=m['shapedirs'].copy();m['shapedirs'][:,0]*=-1
    assert np.array_equal(m['parents'][1:],P[1:])
    return m

def rotations(theta):
    a=np.asarray(theta).reshape(-1,16,3)
    local=Rotation.from_rotvec(a.reshape(-1,3)).as_matrix().reshape(-1,16,3,3)
    world=np.zeros_like(local);world[:,0]=np.eye(3)
    for j in range(1,16):world[:,j]=world[:,P[j]]@local[:,j]
    return world

def pose_from_rot(world, rest):
    rest=np.asarray(rest)
    if rest.ndim==2:rest=np.broadcast_to(rest,(len(world),16,3))
    out=np.zeros((len(world),16,3))
    for j in range(1,16):out[:,j]=out[:,P[j]]+np.einsum('bij,bj->bi',world[:,P[j]],rest[:,j]-rest[:,P[j]])
    return out

def lengths(x):return np.linalg.norm(x[...,1:,:]-x[...,P[1:],:],axis=-1)
def dirs(x):
    b=x[...,1:,:]-x[...,P[1:],:]
    return b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-12)
def reconstruct(q,l):
    out=np.zeros(q.shape[:-2]+(16,3))
    for j in range(1,16):out[...,j,:]=out[...,P[j],:]+q[...,j-1,:]*l[...,j-1,None]
    return out

def frame(rest):
    forward=rest[[1,4,7,10]].mean(0)-rest[0];forward/=np.linalg.norm(forward)
    side=rest[7]-rest[1];side-=side.dot(forward)*forward;side/=np.linalg.norm(side)
    return np.stack([forward,side,np.cross(forward,side)],axis=1)

def features(source,target_lengths,raw=False):
    a=source.reshape(len(source),-1)*1000 if raw else dirs(source).reshape(len(source),-1)
    return np.concatenate([a,target_lengths*1000],axis=1)

def metrics(pred,ref):
    err=(pred-ref)*1000;dist=np.linalg.norm(err,axis=-1)
    return dict(n=len(pred),coordinate_rmse_mm=float(np.sqrt(np.mean(err**2))),mpjpe_mm=float(dist.mean()),distal_origin_mm=float(dist[:,DISTAL].mean()),p95_frame_mpjpe_mm=float(np.quantile(dist.mean(1),.95)),max_frame_mpjpe_mm=float(dist.mean(1).max()),bone_length_mae_mm=float(np.abs(lengths(pred)-lengths(ref)).mean()*1000),**{f'{f}_mpjpe_mm':float(dist[:,1+3*k:4+3*k].mean()) for k,f in enumerate(FINGERS)})
