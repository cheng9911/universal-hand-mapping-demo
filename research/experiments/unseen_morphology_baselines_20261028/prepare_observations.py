"""Separate offline observation generation and online-observation-only fitting."""
import argparse
import json
import time
from human_model import *
from common import dump, sha
WORK = ROOT/'work/unseen_morphology_baselines_20261028'


def generate():
    path = WORK/'observations21.npz'
    if path.exists():
        raise FileExistsError(path)
    d = dict(np.load(ROOT/'work/expansion/data.npz')); data = ManoData()
    observations = []
    for i in range(len(d['ids'])):
        p, _ = data.model(d['beta'][i]).forward(d['theta'][i,1:].ravel())
        assert abs(p[:16]-d['source'][i]).max()<1e-12
        observations.append(p)
    # A strict data boundary: no beta, theta, rotations, or target reference here.
    np.savez_compressed(path,points21_m=np.asarray(observations),source_id=d['ids'],subject=d['subject'],usage=d['usage'],sequence=d['sequence'],frame=d['frame'])
    dump(WORK/'observation_protocol.json',dict(authorization='User confirmed 21 points plus unified rotation fitting on 2026-10-28',observations_sha256=sha(path),point_order='16 native MANO joint origins + index,middle,pinky,ring,thumb surface vertices',tip_vertices=TIPS.tolist(),generation='offline corrected MANO LBS, root orientation removed',source_shape='Recovered from observed canonical wrist/MCP positions with linear least squares; no annotated beta passed online',rotations='Independent per-frame least-squares fit of exact 21-point FK/LBS, analytic Jacobian, minimum-twist initializer',max_nfev=40,prior_weight=0.001,regularization='0.001*(q-q_initializer) concatenated to millimetre residual; deterministic gauge choice',temporal='Fitter is independent-frame; baseline temporal state is separate',limitations=['Fitted synthetic observations, not raw sensor data','21 points do not guarantee exact or stable full-rotation recovery','Geometry recovery depends on accurate canonical wrist frame and ideal MCP observations'],source_sha256=sha(Path(__file__).with_name('human_model.py'))))
    print('generated',len(observations),'observations',flush=True)


def fit():
    path=WORK/'fits21.npz'
    if path.exists():
        raise FileExistsError(path)
    protocol=json.loads((WORK/'observation_protocol.json').read_text())
    assert sha(WORK/'observations21.npz')==protocol['observations_sha256']
    assert sha(Path(__file__).with_name('human_model.py'))==protocol['source_sha256']
    z=dict(np.load(WORK/'observations21.npz'));data=ManoData(); results=[];elapsed=[]
    # Warm-up on training observations, never a reference pose.
    for i in np.flatnonzero(z['usage']=='train')[:20]:
        fit_observation(data,z['points21_m'][i],protocol['max_nfev'],protocol['prior_weight'])
    for i,p in enumerate(z['points21_m']):
        t=time.perf_counter_ns()
        r=fit_observation(data,p,protocol['max_nfev'],protocol['prior_weight'])
        elapsed.append((time.perf_counter_ns()-t)/1e6);results.append(r)
        if (i+1)%1000==0:print('fitted',i+1,'/',len(z['source_id']),flush=True)
    np.savez_compressed(path,source_id=z['source_id'],fit_ms=elapsed,**{k:np.array([r[k] for r in results]) for k in results[0]})
    report={}
    for u in np.unique(z['usage']):
        mask=z['usage']==u; errs=np.array([r['fit_rmse_mm'] for r in results])[mask];t=np.array(elapsed)[mask]
        report[str(u)]=dict(n=int(mask.sum()),mean_frame_rmse_mm=float(errs.mean()),p95_frame_rmse_mm=float(np.quantile(errs,.95)),max_frame_rmse_mm=float(errs.max()),not_converged=int(sum(not results[i]['success'] for i in np.flatnonzero(mask))),timing_ms=dict(mean=float(t.mean()),p95=float(np.quantile(t,.95)),max=float(t.max())))
    dump(WORK/'fit_summary.json',dict(groups=report,fit_sha256=sha(path),observation_protocol_sha256=sha(WORK/'observation_protocol.json'),timing='Preliminary preparation timing; final comparative latency must be measured interleaved.'))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['generate','fit']);args=parser.parse_args()
    generate() if args.stage=='generate' else fit()
