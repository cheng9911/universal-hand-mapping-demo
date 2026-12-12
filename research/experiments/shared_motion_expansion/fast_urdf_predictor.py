"""Compiled URDF topology and vectorized spatial Jacobian; same FK semantics.

Fixed transforms, ancestor membership and local axes are compiled once. Each
call evaluates every joint origin/axis once. No approximation or reduced checks.
"""
import numpy as np
from urdf_geometry import rpy_matrix
class FastPredictor:
 def __init__(self,joints,root,A,B,map_names,contact_specs):
  self.A=np.asarray(A,float);self.B=np.asarray(B,float);self.n=len(joints)
  if any(j.get('type') not in ('revolute','continuous') for j in joints):raise ValueError('FastPredictor currently supports rotational joints only')
  if self.A.ndim!=2 or self.A.shape[0]!=self.n or self.B.shape!=(self.n,):raise ValueError('Invalid coupling matrix or offset dimensions')
  idx={j['name']:i for i,j in enumerate(joints)};child={j['child']:i for i,j in enumerate(joints)};child[root]=self.n
  self.parent=np.array([child[j['parent']] for j in joints]);self.static_R=np.array([rpy_matrix(j['rpy']) for j in joints]);self.xyz=np.array([j['xyz'] for j in joints]);self.axes=np.array([j['axis'] for j in joints])
  axes=self.axes/(np.linalg.norm(self.axes,axis=1,keepdims=True)+1e-12);self.outer=axes[:,:,None]*axes[:,None,:];self.skew=np.zeros((self.n,3,3));x,y,z=axes.T
  self.skew[:,0,1]=-z;self.skew[:,0,2]=y;self.skew[:,1,0]=z;self.skew[:,1,2]=-x;self.skew[:,2,0]=-y;self.skew[:,2,1]=x
  self.eye=np.eye(3);remaining=set(range(self.n));order=[];known={self.n}
  while remaining:
   ready=sorted(j for j in remaining if self.parent[j] in known)
   if not ready:raise ValueError('URDF has disconnected/cyclic topology')
   order.extend(ready);known.update(ready);remaining.difference_update(ready)
  self.order=order;self.base_indices=np.array([idx[n] for n in map_names],int);self.site_links=np.array([child[n] for n,_ in contact_specs],int);self.offsets=np.array([p for _,p in contact_specs],float).reshape(-1,3)
  chains=[None]+[self.parent[j] for j in self.base_indices]+list(self.site_links);self.ancestors=np.zeros((len(chains),self.n),float)
  for p,j in enumerate(chains):
   while j is not None and j!=self.n:self.ancestors[p,j]=1;j=self.parent[j]
 def __call__(self,u,with_jacobian=False):
  q=self.A@u+self.B;c=np.cos(q)[:,None,None];s=np.sin(q)[:,None,None];local=c*self.eye+(1-c)*self.outer+s*self.skew
  rotations=np.empty((self.n+1,3,3));positions=np.empty((self.n+1,3));rotations[self.n]=self.eye;positions[self.n]=0;world_axes=np.empty((self.n,3)) if with_jacobian else None
  for j in self.order:
   parent=self.parent[j];r=rotations[parent]@self.static_R[j];positions[j]=positions[parent]+rotations[parent]@self.xyz[j];rotations[j]=r@local[j]
   if with_jacobian:world_axes[j]=r@self.axes[j]
  points=np.concatenate([np.zeros((1,3)),positions[self.base_indices],positions[self.site_links]+np.einsum('pij,pj->pi',rotations[self.site_links],self.offsets)],axis=0)
  if not with_jacobian:return points,q
  full=np.cross(world_axes[None],points[:,None]-positions[None,:self.n])*self.ancestors[:,:,None]
  jac=full.transpose(0,2,1)@self.A
  return points,q,jac
