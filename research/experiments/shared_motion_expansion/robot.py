"""Active-space bounded IK. Receives only an observed target skeleton."""
from common import *
from urdf_geometry import parse_urdf,fk
from urdf_coupling import parse,coupling
from fast_urdf_predictor import FastPredictor
from scipy.optimize import least_squares
import time

class Robot:
    def __init__(self, urdf=None, skeleton=None, mapnames=None):
        path=Path(urdf) if urdf is not None else ROOT/'left/linkerhand_l20_left.urdf'
        self.urdf_path=path.resolve()
        _,self.joints,self.root=parse_urdf(path)
        _,js,by,_=parse(path);self.active,self.A,self.b=coupling(js,by)
        n=len(self.active);self.lo=np.full(n,-np.inf);self.hi=np.full(n,np.inf);self.velocity=np.full(n,np.inf)
        self.full_lo=np.array([j['limit'].get('lower',-np.inf) for j in js]);self.full_hi=np.array([j['limit'].get('upper',np.inf) for j in js])
        # Every URDF mimic chain here has a single independent driver. Intersect passive limits too.
        for k,j in enumerate(js):
            nz=np.flatnonzero(self.A[k])
            if len(nz)>1:raise ValueError('general coupled inequality needs different solver')
            if not len(nz):continue
            a=int(nz[0]);c=self.A[k,a];l=(self.full_lo[k]-self.b[k])/c;h=(self.full_hi[k]-self.b[k])/c
            self.lo[a]=max(self.lo[a],min(l,h));self.hi[a]=min(self.hi[a],max(l,h));self.velocity[a]=min(self.velocity[a],j['limit'].get('velocity',np.inf)/abs(c))
        assert np.isfinite(self.lo).all() and np.isfinite(self.hi).all() and (self.hi>self.lo).all()
        self.skeleton_path=None if mapnames is not None else (Path(skeleton) if skeleton is not None else ROOT/'artifacts/custom_mano_left_skeleton.npz')
        if mapnames is None:
            with np.load(self.skeleton_path) as sk:self.mapnames=sk['source_joint_names'][1:].tolist()
        else:self.mapnames=list(mapnames)
        self.forward=FastPredictor(self.joints,self.root,self.A,self.b,self.mapnames,[])
    def solve(self,target,mode='hybrid',previous=None,dt=None,max_nfev=40):
        if target.shape!=(16,3) or not np.isfinite(target).all():raise ValueError('expected finite16x3 target, metres')
        t0=time.perf_counter();lo=self.lo.copy();hi=self.hi.copy()
        if previous is not None:
            if dt is None or not np.isfinite(dt) or dt<=0:raise ValueError('temporal mode requires explicit positive dt seconds')
            lo=np.maximum(lo,previous-self.velocity*dt);hi=np.minimum(hi,previous+self.velocity*dt)
        # TRF can terminate at a bound before expanding its tiny trust region.
        margin=.01*(hi-lo) if previous is None else np.full_like(lo,1e-8)
        initial=np.clip(np.zeros(len(lo)) if previous is None else previous,lo+margin,hi-margin)
        tv=target[1:]-target[P[1:]];cache={}
        def calculate(u):
            if 'u' in cache and np.array_equal(u,cache['u']):return cache['r'],cache['j']
            p,q,J=self.forward(u,True);res=[];jac=[]
            if mode=='hybrid':res.append((p-target).ravel());jac.append(J.reshape(-1,len(u)))
            res.append((p[1:]-p[P[1:]]-tv).ravel());jac.append((J[1:]-J[P[1:]]).reshape(-1,len(u)))
            if previous is not None:res.append(.001*(u-previous)/dt);jac.append(.001*np.eye(len(u))/dt)
            rr=np.concatenate(res);jj=np.concatenate(jac);cache.update(u=u.copy(),r=rr,j=jj);return rr,jj
        result=least_squares(lambda u:calculate(u)[0],initial,jac=lambda u:calculate(u)[1],bounds=(lo,hi),max_nfev=max_nfev,ftol=1e-7,xtol=1e-7,gtol=1e-8,x_scale='jac')
        u=result.x;fallback=not np.isfinite(u).all()
        if fallback:u=initial
        points,q=self.forward(u)
        status=dict(success=bool(result.success and not fallback),status=int(result.status),nfev=result.nfev,fallback=fallback,seconds=time.perf_counter()-t0,limit_active=bool(np.any(np.minimum(u-lo,hi-u)<1e-5)),full_limit_violation_rad=float(max(np.max(self.full_lo-q),np.max(q-self.full_hi),0)),objective_norm_m=float(np.linalg.norm(calculate(u)[0])),tracking_mpjpe_mm=float(np.linalg.norm(points-target,axis=-1).mean()*1000))
        return u,q,points,status

def validate():
    r=Robot();rng=np.random.default_rng(20261027);fkerr=[];jacerr=[];mimic=[];maxlim=0
    for _ in range(30):
        u=rng.uniform(r.lo,r.hi);p,q,J=r.forward(u,True);pos,_=fk(r.joints,r.root,q);reference=np.stack([np.zeros(3)]+[pos[n] for n in r.mapnames]);fkerr.append(float(abs(p-reference).max()))
        fd=np.empty_like(J)
        for k in range(len(u)):
            du=np.eye(len(u))[k]*1e-6;fd[:,:,k]=(r.forward(u+du)[0]-r.forward(u-du)[0])/2e-6
        jacerr.append(float(abs(fd-J).max()));maxlim=max(maxlim,float(np.maximum(r.full_lo-q,0).max()),float(np.maximum(q-r.full_hi,0).max()))
        names=[j['name'] for j in r.joints]
        for k,j in enumerate(r.joints):
            if j['mimic']:
                m=j['mimic'];mimic.append(abs(q[k]-m['multiplier']*q[names.index(m['joint'])]-m['offset']))
    assert max(fkerr)<1e-9 and max(jacerr)<1e-7 and max(mimic)<1e-12 and maxlim<1e-12
    # Reachable target and known-time synthetic movement validate solver mechanics, not study efficacy.
    u0=(r.lo+r.hi)/2;target=r.forward(u0)[0];u,q,p,status=r.solve(target)
    err=float(np.linalg.norm(p-target,axis=-1).mean()*1000);assert err<.1,(err,status)
    u1,_,_,st=r.solve(r.forward(r.hi)[0],previous=u0,dt=.02)
    verror=float(np.maximum(abs(u1-u0)-r.velocity*.02,0).max());assert verror<1e-10
    output=dict(independent_fk_max_abs_m=max(fkerr),jacobian_fd_max_abs_m_per_rad=max(jacerr),mimic_max_residual_rad=float(max(mimic)),full_limit_violation_rad=maxlim,reachable_target_mpjpe_mm=err,synthetic_dt_velocity_violation_rad=verror,active_joint_names=r.active,full_joint_names=[j['name'] for j in r.joints],A=r.A.tolist(),b=r.b.tolist(),active_lower=r.lo.tolist(),active_upper=r.hi.tolist(),active_velocity=r.velocity.tolist(),semantic_points=r.mapnames)
    dump(OUT/'robot_validation.json',output);print(json.dumps({k:v for k,v in output.items() if isinstance(v,float)},indent=2))
if __name__=='__main__':validate()
