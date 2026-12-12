"""Upstream VectorOptimizer, with exact human FK as its sole model adapter."""
import runtime
from target_models import *
from dex_retargeting.optimizer import VectorOptimizer
from dex_retargeting.seq_retarget import SeqRetargeting
from dex_retargeting.optimizer_utils import LPFilter
import time


def rest_size(model):
    # One global size, not per-vector target changes. Only static geometry.
    p = model.forward(np.zeros(45))[0]
    return np.linalg.norm(p[16:] - p[0], axis=1).mean()


class DexVector:
    def __init__(self, model, scaling=1.0):
        self.robot = HumanKinematics(model)
        self.optimizer = VectorOptimizer(self.robot, self.robot.dof_joint_names,
            ['joint0']*5, [f'tip_{i}' for i in range(5)],
            np.array([[0]*5, list(range(16,21))]), scaling=scaling)
        # Defaults of RetargetingConfig, not Allegro-specific configuration.
        self.seq = SeqRetargeting(self.optimizer, lp_filter=LPFilter(0.1))

    def __call__(self, observed21):
        start=time.perf_counter()
        vectors=observed21[16:]-observed21[0]
        prep=time.perf_counter()-start;start=time.perf_counter()
        q=self.seq.retarget(vectors)
        elapsed=time.perf_counter()-start
        status=int(self.optimizer.opt.last_optimize_result())
        raw=self.seq.last_qpos.copy()
        start=time.perf_counter();points=self.robot.human.forward(q)[0]
        post=time.perf_counter()-start
        return dict(points=points,q=q,raw_q=raw,status=status,
                    failed=status<0, fallback=status<0,
                    objective=float(self.optimizer.opt.last_optimum_value()),
                    nfev=int(self.optimizer.opt.get_numevals()),
                    prep_s=prep,map_s=elapsed,post_s=post)


def verify():
    import torch
    torch.set_num_threads(1)
    data=ManoData();d=dict(np.load(ROOT/'work/expansion/data.npz'))
    i=int(np.flatnonzero(d['split']=='train')[0]);model=data.model(d['beta'][i])
    solver=DexVector(model);q=d['theta'][i,1:].ravel().copy()
    observation=model.forward(q)[0]
    q0=q*.7;last=q*.4
    fun=solver.optimizer.get_objective_function(observation[16:]-observation[0],np.array([]),last)
    grad=np.zeros(45);fun(q0,grad)
    eps=1e-6;fd=np.empty(45)
    for j in range(45):
        v=np.zeros(45);v[j]=eps
        fd[j]=(fun(q0+v,np.array([]))-fun(q0-v,np.array([])))/(2*eps)
    # The extra gradient is explicitly present in upstream, but its scalar
    # objective omits the associated norm penalty. Verify the FK contribution.
    delta=grad-fd-2*solver.optimizer.norm_delta*(q0-last)
    assert abs(delta).max()<1e-7,abs(delta).max()
    result=solver(observation)
    assert np.isfinite(result['points']).all()
    dump(WORK/'dex_adapter_verification.json',dict(training_id=str(d['ids'][i]),
        max_gradient_error_after_accounting_for_upstream_norm_term=float(abs(delta).max()),
        status=result['status'],nfev=result['nfev'],
        objective=result['objective'],mapping_ms=result['map_s']*1000,
        note='Smoke/derivative verification on training only; no method effectiveness claim.'))
    print('Verified native VectorOptimizer with human FK',result['status'],result['nfev'],flush=True)


if __name__=='__main__':verify()
