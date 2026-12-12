"""Native arbitrary-skeleton S2H head on the approved human Custom model."""
from s2h_adapter import *
from custom_model import custom_model
from utils.armatures import MixamoArmature
from utils.armature_config import config_mixamo_armature
from common import dump,sha

ORDER=np.array([0,4,5,6,17,10,11,12,19,7,8,9,18,1,2,3,16,13,14,15,20])
INVERSE=np.argsort(ORDER)


def custom_armature():
    config_mixamo_armature();model=custom_model();rest=np.concatenate([model.rest,model.tips])[ORDER]
    parents=np.array([-1]+[0 if (i-1)%4==0 else i-1 for i in range(1,21)])
    offsets=rest-rest[np.maximum(parents,0)];offsets[0]=0
    # Available target-human geometry lacks a skinned surface. Use the native
    # MANO training-mean bend directions, projected onto each Custom bone's
    # normal plane, and the official twist/bend/cross-product frame construction.
    d=np.load(runtime.ROOT/'work/expansion/data.npz');beta=d['beta'][d['split']=='train'].mean(0)
    mean_arm=make_armature(torch.tensor(beta,dtype=torch.float32)[None])
    bend=mean_arm.m_tbs[0,:,:, :,1].numpy();frames=[]
    for f in range(5):
        joints=rest[1+4*f:5+4*f];twist=np.diff(joints,axis=0);twist=np.concatenate([twist,twist[-1:]])
        twist/=np.linalg.norm(twist,axis=1,keepdims=True)
        y=bend[f]-(bend[f]*twist).sum(1)[:,None]*twist;y/=np.linalg.norm(y,axis=1,keepdims=True)
        z=np.cross(twist,y);frames.append(np.stack([twist,y,z],axis=-1))
    frames=np.stack(frames)
    assert abs(np.linalg.det(frames)-1).max()<1e-6
    arm=MixamoArmature(False,torch.tensor(frames.transpose(0,1,3,2).copy(),dtype=torch.float32)[None],
                      None,torch.tensor(offsets,dtype=torch.float32)[None])
    normalized=arm.hand_offsets/arm.hand_offsets[:,[1]].norm(dim=-1,keepdim=True)
    return model,arm,normalized


def verify():
    torch.set_num_threads(1);model,arm,off=custom_armature();d=np.load(runtime.ROOT/'work/expansion/data.npz');errors=[]
    for i in np.flatnonzero(d['split']=='train')[::1000]:
        q=d['theta'][i,1:].reshape(45)
        aa=torch.tensor(np.concatenate([np.zeros((1,3)),q.reshape(15,3),np.zeros((5,3))]),dtype=torch.float32)
        arm.hand_rotations=axis_angle_to_quaternion(aa)[ORDER][None,None]
        native=arm.joints[0,0].numpy()[INVERSE];ours=model.forward(q)[0]
        errors.append(float(abs(native-ours).max()))
    assert max(errors)<1e-6
    p=runtime.WORK/'custom_s2h_geometry.npz'
    np.savez_compressed(p,offsets=arm.hand_offsets.numpy(),m_tbs=arm.m_tbs.numpy(),normalized_offsets=off.numpy(),order=ORDER)
    dump(runtime.WORK/'custom_s2h_verification.json',dict(native_fk_max_m=max(errors),geometry_sha256=sha(p),
        definition='Native MixamoArmature arbitrary-skeleton interface, 21-point human Custom, full human rotations; no robot mimic proxy.',
        tbs='Twist along Custom bones; train-mean MANO bend axes projected perpendicular; splay=cross(twist,bend). Explicit geometry-only frame adapter; no test motion/reference used.'))
    print('Native Custom skeleton verified',max(errors))


if __name__=='__main__':verify()
