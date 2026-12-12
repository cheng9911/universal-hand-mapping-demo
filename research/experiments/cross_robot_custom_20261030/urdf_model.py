"""Read-only URDF adapter: fixed joints, explicit semantic sites and affine mimic.

No coupling or limit is relaxed. Zero-width actuator intersections are eliminated
algebraically, with the locked coordinates exposed in the audit.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/shared_motion_expansion'))
from urdf_coupling import parse,coupling
from robot import Robot

class Model(Robot):
    def __init__(self,path,sites=None):
        self.path=Path(path);self.links,self.joints,by,self.root=parse(path)
        self.declared_active,A,b=coupling(self.joints,by)
        self.original_A=A.copy();self.original_b=b.copy()
        self.n=len(self.joints);self.idx={j['name']:i for i,j in enumerate(self.joints)}
        self.child={j['child']:i for i,j in enumerate(self.joints)};self.child[self.root]=self.n
        self.parent=np.array([self.child[j['parent']] for j in self.joints]);known={self.n};left=set(range(self.n));self.order=[]
        while left:
            ready=sorted(j for j in left if self.parent[j] in known)
            if not ready:raise ValueError('disconnected/cyclic URDF')
            self.order+=ready;left.difference_update(ready);known.update(ready)
        self.rot=Rotation.from_euler('xyz',[j['origin_rpy'] for j in self.joints]).as_matrix()
        self.xyz=np.array([j['origin_xyz'] for j in self.joints]);self.axes=np.array([j['axis'] for j in self.joints])
        self.movable=np.array([j['type']!='fixed' for j in self.joints])
        assert all(j['type'] in ['fixed','revolute','continuous'] for j in self.joints)
        self.full_lo=np.array([j['limit'].get('lower',-np.inf) for j in self.joints])
        self.full_hi=np.array([j['limit'].get('upper',np.inf) for j in self.joints])
        lo=np.full(len(self.declared_active),-np.inf);hi=-lo.copy()
        for k in range(self.n):
            nz=np.flatnonzero(A[k])
            if len(nz)>1:raise ValueError('multi-driver limit requires polytope solver')
            if not len(nz):
                assert self.full_lo[k]<=b[k]<=self.full_hi[k]
                continue
            a=nz[0];v=sorted([(self.full_lo[k]-b[k])/A[k,a],(self.full_hi[k]-b[k])/A[k,a]])
            lo[a]=max(lo[a],v[0]);hi[a]=min(hi[a],v[1])
        assert np.all(hi>=lo) and np.isfinite(lo).all() and np.isfinite(hi).all()
        locked=hi-lo<1e-12;free=~locked
        self.locked={n:float(lo[i]) for i,n in enumerate(self.declared_active) if locked[i]}
        self.A=A[:,free];self.b=b+A[:,locked]@lo[locked]
        self.active=[n for i,n in enumerate(self.declared_active) if free[i]];self.lo=lo[free];self.hi=hi[free]
        self.velocity=np.full(len(self.active),np.inf)
        self.zero=np.clip(np.zeros(len(self.lo)),self.lo,self.hi)
        x,y,z=self.axes.T;self.skew=np.zeros((self.n,3,3));self.skew[:,0,1]=-z;self.skew[:,1,0]=z;self.skew[:,0,2]=y;self.skew[:,2,0]=-y;self.skew[:,1,2]=-x;self.skew[:,2,1]=x
        self.outer=self.axes[:,:,None]*self.axes[:,None,:]
        self.set_sites(sites or [{'link':self.root,'offset':[0,0,0]}])
    def set_sites(self,sites):
        self.sites=sites;self.site_idx=np.array([self.child[s['link']] for s in sites]);self.offset=np.array([s.get('offset',[0,0,0]) for s in sites])
        self.ancestor=np.zeros((len(sites),self.n))
        for k,j in enumerate(self.site_idx):
            while j!=self.n:
                self.ancestor[k,j]=self.movable[j];j=self.parent[j]
    def forward(self,u,with_jacobian=False):
        q=self.A@u+self.b;c=np.cos(q)[:,None,None];sn=np.sin(q)[:,None,None]
        local=c*np.eye(3)+(1-c)*self.outer+sn*self.skew
        R=np.empty((self.n+1,3,3));p=np.empty((self.n+1,3));R[self.n]=np.eye(3);p[self.n]=0
        axes=np.empty((self.n,3)) if with_jacobian else None
        for j in self.order:
            par=self.parent[j];r=R[par]@self.rot[j];p[j]=p[par]+R[par]@self.xyz[j]
            R[j]=r@local[j] if self.movable[j] else r
            if with_jacobian:axes[j]=r@self.axes[j]
        points=p[self.site_idx]+np.einsum('kij,kj->ki',R[self.site_idx],self.offset)
        if not with_jacobian:return points,q
        full=np.cross(axes[None],points[:,None]-p[None,:self.n])*self.ancestor[:,:,None]
        return points,q,full.transpose(0,2,1)@self.A
    def independent(self,u):
        q=self.A@u+self.b;T={self.root:np.eye(4)}
        for k in self.order:
            j=self.joints[k];o=np.eye(4);o[:3,:3]=Rotation.from_euler('xyz',j['origin_rpy']).as_matrix();o[:3,3]=j['origin_xyz']
            r=np.eye(4)
            if j['type']!='fixed':r[:3,:3]=Rotation.from_rotvec(np.array(j['axis'])*q[k]).as_matrix()
            T[j['child']]=T[j['parent']]@o@r
        return np.array([(T[s['link']]@np.r_[s.get('offset',[0,0,0]),1])[:3] for s in self.sites])
    def joint_site(self,name,**meta):
        return dict(link=self.joints[self.idx[name]]['child'],offset=[0.,0.,0.],joint=name,**meta)
    def audit(self):
        return dict(urdf=str(self.path),root=self.root,joints=self.joints,declared_actuators=self.declared_active,effective_actuators=self.active,locked_actuators=self.locked,active_lower=self.lo.tolist(),active_upper=self.hi.tolist(),A=self.A.tolist(),b=self.b.tolist(),sites=self.sites)
    def validate(self,seed=20261030):
        rng=np.random.default_rng(seed);fkerr=[];jacerr=[];limerr=[]
        for _ in range(15):
            u=rng.uniform(self.lo,self.hi);p,q,J=self.forward(u,True);fkerr.append(float(np.max(abs(p-self.independent(u)))))
            fd=np.stack([(self.forward(u+np.eye(len(u))[k]*1e-6)[0]-self.forward(u-np.eye(len(u))[k]*1e-6)[0])/2e-6 for k in range(len(u))],axis=-1)
            jacerr.append(float(np.max(abs(J-fd))));limerr.append(float(max(0,np.max(self.full_lo-q),np.max(q-self.full_hi))))
        assert max(fkerr)<1e-10 and max(jacerr)<1e-7 and max(limerr)<1e-10
        return dict(fk_max_abs_m=max(fkerr),jacobian_max_abs_m_per_rad=max(jacerr),full_limit_violation_rad=max(limerr),random_configurations=15)
