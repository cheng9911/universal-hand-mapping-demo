"""Shared human targets and a dex-retargeting kinematics interface.

The optimizer is upstream code. This adapter changes only the FK provider to
the exact human model, including deformable MANO surface landmarks.
"""
from human_model import *
from common import sha, dump
import xml.etree.ElementTree as ET
WORK = ROOT/'work/unseen_morphology_baselines_20261028'


def target_betas(d):
    result = {}
    for i, name in enumerate(d['target_names']):
        if d['target_group'][i] not in ['train', 'val', 'test']:
            continue
        split, _, sid = str(name).split('_')
        mask = (d['split']==split)&(d['subject']==int(sid))
        result[i] = d['beta'][mask].mean(0)
    return result


class HumanKinematics:
    """RobotWrapper-compatible interface with human SO(3) joint semantics.

Axis-angle coordinates are used for optimization. Exported URDF uses intrinsic
XYZ Euler coordinates; tests convert rotations, never copy these 45 numbers.
All 15 rotations may range over SO(3); no claimed physiological hard bounds.
"""
    def __init__(self, model):
        self.human = model
        self.dof = 45
        self.dof_joint_names = [f'joint{j}_{a}' for j in range(1,16) for a in 'xyz']
        self.link_names = [f'joint{i}' for i in range(16)] + [f'tip_{i}' for i in range(5)]
        self.joint_limits = np.tile([-np.pi, np.pi], (45,1))
        self.q0 = np.zeros(45)
        self.cached_q = None

    def get_link_index(self, name):
        return self.link_names.index(name)

    def compute_forward_kinematics(self, q):
        if self.cached_q is not None and np.array_equal(q,self.cached_q):
            return
        self.points,self.world,self.jac,self.dw=self.human.forward(q,True)
        self.cached_q=np.asarray(q).copy()

    def get_link_pose(self, index):
        t=np.eye(4);j=index if index<16 else TIP_PARENTS[index-16]
        t[:3,:3]=self.world[j];t[:3,3]=self.points[index]
        return t

    def compute_single_link_local_jacobian(self, q, index):
        self.compute_forward_kinematics(q)
        j=index if index<16 else TIP_PARENTS[index-16]
        w=self.world[j];angular=self.dw[j] @ w.T
        angular=np.stack([angular[:,2,1],angular[:,0,2],angular[:,1,0]])
        return np.vstack([w.T @ self.jac[index],w.T @ angular])


def export_urdf(rest,path):
    robot=ET.Element('robot',name='human_mano_kinematics')
    ET.SubElement(robot,'link',name='joint0')
    for j in range(1,16):
        parent=f'joint{P[j]}'
        for k,a in enumerate('xyz'):
            child=f'joint{j}' if k==2 else f'joint{j}_{a}_intermediate'
            ET.SubElement(robot,'link',name=child)
            node=ET.SubElement(robot,'joint',name=f'joint{j}_{a}',type='revolute')
            ET.SubElement(node,'parent',link=parent);ET.SubElement(node,'child',link=child)
            xyz=rest[j]-rest[P[j]] if k==0 else np.zeros(3)
            ET.SubElement(node,'origin',xyz=' '.join(f'{x:.17g}' for x in xyz),rpy='0 0 0')
            ET.SubElement(node,'axis',xyz=' '.join(str(int(v)) for v in np.eye(3)[k]))
            ET.SubElement(node,'limit',lower=str(-np.pi),upper=str(np.pi),effort='1',velocity='100')
            parent=child
    ET.indent(robot)
    ET.ElementTree(robot).write(path,encoding='utf-8',xml_declaration=True)


def verify():
    import pinocchio as pin
    d=dict(np.load(ROOT/'work/expansion/data.npz'));data=ManoData();betas=target_betas(d)
    out=WORK/'human_urdf';out.mkdir(exist_ok=True)
    rng=np.random.default_rng(1901);pose=np.r_[np.flatnonzero(d['split']=='train')[::100],np.flatnonzero(d['split']=='val')[::100]]
    report=[]
    for ti,rest in enumerate(d['target_rest']):
        path=out/(str(d['target_names'][ti])+'.urdf');export_urdf(rest,path)
        model=pin.buildModelFromUrdf(str(path));pd=model.createData();names=list(model.names)
        idx=np.array([model.joints[names.index(f'joint{j}_{a}')].idx_q for j in range(1,16) for a in 'xyz'])
        max_pos=max_rot=0.
        for i in pose:
            r=Rotation.from_rotvec(d['theta'][i,1:])
            q=np.zeros(model.nq);q[idx]=r.as_euler('XYZ').ravel()
            pin.forwardKinematics(model,pd,q);pin.updateFramePlacements(model,pd)
            pp=np.array([pd.oMf[model.getFrameId(f'joint{j}')].translation for j in range(16)])
            ww=np.array([pd.oMf[model.getFrameId(f'joint{j}')].rotation for j in range(16)])
            from common import pose_from_rot
            ref=pose_from_rot(d['world_rotations'][i:i+1],rest)[0]
            max_pos=max(max_pos,float(abs(pp-ref).max()));max_rot=max(max_rot,float(abs(ww-d['world_rotations'][i]).max()))
        if ti in betas:
            assert abs(data.model(betas[ti]).rest-rest).max()<1e-12
        assert max_pos<1e-12 and max_rot<1e-12
        report.append(dict(target=str(d['target_names'][ti]),urdf_sha256=sha(path),max_position_m=max_pos,max_rotation_component=max_rot))
    dump(WORK/'human_urdf_verification.json',dict(targets=report,poses_per_target=len(pose),coordinates='intrinsic XYZ Euler serial revolutes; offline axis-angle conversion tested',limits='Full SO(3), parameter bounds [-pi,pi]; no physiological ROM claim',scope='Exact 16 joint origins/orientations. Deformable surface tips use exact LBS FK adapter, not rigid URDF links. Custom keeps human rotations and historical rest geometry.'))
    np.savez_compressed(WORK/'native_target_betas.npz',target_index=np.array(list(betas)),beta=np.array(list(betas.values())))
    print('Verified',len(report),'human targets;',len(pose),'poses each; max FK',max(r['max_position_m'] for r in report))


if __name__=='__main__':
    verify()
