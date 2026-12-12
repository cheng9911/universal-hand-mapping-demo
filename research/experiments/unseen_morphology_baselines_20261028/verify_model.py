"""Independent SMPL-X LBS, finite differences, and no-pose fitting checks."""
import runtime
from human_model import *
from common import dump, sha
import torch
from smplx.lbs import lbs


def main():
    torch.set_num_threads(1)
    data = ManoData(); d = dict(np.load(ROOT/'work/expansion/data.npz'))
    rng = np.random.default_rng(714)
    ids = rng.choice(np.flatnonzero(d['split']=='train'), 12, replace=False)
    errors = []; jac_errors = []; fit = []
    tensor = lambda x: torch.tensor(x, dtype=torch.float64)
    for i in ids:
        h = data.model(d['beta'][i]); q = d['theta'][i,1:].ravel()
        p,w,j,_ = h.forward(q,True)
        assert np.max(abs(p[:16]-d['source'][i])) < 1e-12
        verts,joints = lbs(tensor(d['beta'][i:i+1]),tensor(np.r_[np.zeros(3),q][None]),tensor(data.template),tensor(data.shape_dirs),tensor(data.pose_dirs.reshape(-1,135).T),tensor(data.jreg),torch.tensor(np.r_[-1,P[1:]],dtype=torch.long),tensor(data.weights))
        ref = np.concatenate([joints[0].numpy(),verts[0,TIPS].numpy()])-joints[0,0].numpy()
        errors.append(float(abs(p-ref).max()))
        for k in range(45):
            step = np.eye(45)[k]*1e-6
            fd = (h.forward(q+step)[0]-h.forward(q-step)[0])/(2e-6)
            jac_errors.append(float(abs(fd-j[:,:,k]).max()))
        result = fit_observation(data,p)
        fit.append(dict(source_index=int(i),shape_error=float(abs(result['beta']-d['beta'][i]).max()),fit_rmse_mm=result['fit_rmse_mm'],status=result['status'],nfev=result['nfev']))
    # SMPL-X Rodrigues uses an epsilon approximation; tolerate sub-nanometre error.
    assert max(errors)<1e-8, max(errors)
    assert max(jac_errors)<1e-7, max(jac_errors)
    assert max(r['shape_error'] for r in fit)<1e-9
    report=dict(n_training_checks=len(ids),smplx_lbs_max_difference_m=max(errors),jacobian_fd_max_difference=max(jac_errors),shape_design_rank=int(np.linalg.matrix_rank(data.shape_design)),shape_design_condition=float(np.linalg.cond(data.shape_design)),fits=fit,source_sha256=sha(Path(__file__).with_name('human_model.py')),data_sha256=sha(ROOT/'work/expansion/data.npz'),tip_vertex_ids=TIPS.tolist(),meaning='True MANO LBS surface vertices appended to 16 FK joint origins. This is a fitted synthetic observation benchmark, not measured sensor accuracy.')
    dump(runtime.WORK/'model_verification.json',report)
    print(report)


if __name__=='__main__':
    main()
