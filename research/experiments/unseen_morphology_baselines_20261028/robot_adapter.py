"""Official Vector optimizer on original coupled robot kinematics and limits."""
from dex_adapter import *
from robot import Robot
from fast_urdf_predictor import FastPredictor
from urdf_geometry import fk
import json


class CoupledRobotKinematics:
    def __init__(self):
        self.robot=Robot();r=self.robot
        markers=json.loads((WORK/'custom_tip_geometry_proposal.json').read_text())['robot_landmarks']
        self.markers=[(v['finger']+'_distal',np.array(v['tip_local_m'])) for v in markers]
        self.forward=FastPredictor(r.joints,r.root,r.A,r.b,r.mapnames,self.markers)
        self.dof=len(r.active);self.dof_joint_names=list(r.active);self.joint_limits=np.stack([r.lo,r.hi],axis=1)
        self.q0=np.zeros(self.dof);self.link_names=['wrist']+[f'origin_{i}' for i in range(1,16)]+[f'tip_{i}' for i in range(5)]
        by={j['name']:j for j in r.joints};self.orientation_links=[r.root]+[by[n]['child'] for n in r.mapnames]+[p[0] for p in self.markers]
        self.cached_q=None

    def get_link_index(self,name):return self.link_names.index(name)

    def compute_forward_kinematics(self,q):
        if self.cached_q is not None and np.array_equal(q,self.cached_q):return
        self.points,self.full_q,self.jac=self.forward(q,True)
        _,self.transforms=fk(self.robot.joints,self.robot.root,self.full_q);self.cached_q=np.asarray(q).copy()

    def get_link_pose(self,index):
        t=self.transforms[self.orientation_links[index]].copy();t[:3,3]=self.points[index];return t

    def compute_single_link_local_jacobian(self,q,index):
        self.compute_forward_kinematics(q);rot=self.get_link_pose(index)[:3,:3]
        # VectorOptimizer consumes translational rows only.
        return np.vstack([rot.T@self.jac[index],np.zeros((3,self.dof))])


def make_robot_vector():
    k=CoupledRobotKinematics()
    opt=VectorOptimizer(k,k.dof_joint_names,['wrist']*5,[f'tip_{i}' for i in range(5)],np.array([[0]*5,list(range(16,21))]))
    return k,opt,SeqRetargeting(opt,lp_filter=LPFilter(.1))


def verify():
    k=CoupledRobotKinematics();rng=np.random.default_rng(1204);e=[]
    for _ in range(8):
        q=rng.uniform(k.joint_limits[:,0],k.joint_limits[:,1]);p,full,j=k.forward(q,True)
        origins,transforms=fk(k.robot.joints,k.robot.root,full)
        tips=np.array([transforms[link][:3,:3]@point+transforms[link][:3,3] for link,point in k.markers])
        assert abs(tips-p[16:]).max()<1e-9
        for i in range(k.dof):
            delta=np.zeros(k.dof);delta[i]=1e-6
            fd=(k.forward(q+delta)[0]-k.forward(q-delta)[0])/2e-6;e.append(float(abs(fd-j[:,:,i]).max()))
    assert max(e)<1e-7
    dump(WORK/'robot_marker_verification.json',dict(max_jacobian_error_m_per_rad=max(e),active_joint_names=k.dof_joint_names,
        limits=k.joint_limits.tolist(),coupling_A=k.robot.A.tolist(),coupling_b=k.robot.b.tolist(),
        urdf_sha256=sha(ROOT/'left/linkerhand_l20_left.urdf'),landmarks=[dict(link=l,point=p.tolist()) for l,p in k.markers],
        semantics='Original URDF active/passive coupling and intersection of all joint limits; native Vector receives active coordinates.'))
    print('Coupled robot landmarks verified',max(e))


if __name__=='__main__':
    import json
    verify()
