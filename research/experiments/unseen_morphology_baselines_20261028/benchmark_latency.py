"""Dedicated interleaved online latency; never uses reference poses or targets.

Run after all training processes have exited. Accuracy artifacts are loaded only
after prediction for replay verification, not for initialization or tuning.
"""
from run_human_comparison import *
from s2h_online import S2HOnline,load_completed
from custom_model import custom_model
from robot_adapter import Robot,make_robot_vector
import os

SEEDS=[7,17,27]


class HumanRunner:
    def __init__(self,kind,model,data,net=None,beta=None):
        self.kind=kind;self.data=data;self.model=model;self.net=net
        self.target_size=rest_size(model);self.tlength=lengths(model.rest)
        self.solver=DexVector(model) if kind.startswith('dex') else (S2HOnline(net,beta,data) if kind.startswith('s2h') else None)

    def reset(self):
        if self.kind.startswith('dex'):self.solver=DexVector(self.model)
        elif self.kind.startswith('s2h'):self.solver.reset()

    def __call__(self,ob):
        if self.kind.startswith('ours'):return ours_call(*self.net,ob,self.tlength)
        if self.kind.startswith('s2h'):return self.solver(ob,score_semantics=False)
        extra=0.
        if self.kind.endswith('_B'):
            start=time.perf_counter();self.solver.optimizer.scaling=self.target_size/rest_size(self.data.model(self.data.infer_shape(ob)));extra=time.perf_counter()-start
        r=self.solver(ob);r['prep_s']+=extra;return r


def run(collection,smoke=False):
    import torch
    torch.set_num_threads(1)
    out=WORK/'latency';out.mkdir(exist_ok=True)
    prefix=out/('smoke_'+collection if smoke else collection)
    if prefix.with_suffix('.json').exists():
        assert sha(prefix.with_suffix('.npz'))==json.loads(prefix.with_suffix('.json').read_text())['output_sha256'];return
    assert all(os.environ.get(k)=='1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'])
    if not smoke:
        for proc in json.loads((WORK/'s2h_training_processes.json').read_text()):
            p=Path(f"/proc/{proc['pid']}/cmdline")
            assert not p.exists() or b's2h_native_data.py' not in p.read_bytes(),'Training is still running'
    data=ManoData();obs=dict(np.load(WORK/'observations21.npz'))
    geo=dict(np.load(WORK/'target_geometry.npz'));native=dict(np.load(WORK/'native_target_betas.npz'))
    betas=dict(zip(native['target_index'],native['beta']))
    nets={f'ours_seed{s}':load_net(WORK/f'ours_retrain/models/D_seed{s}.npz') for s in SEEDS}
    if not smoke:nets.update({f's2h_seed{s}':load_completed(s,custom=collection=='robot')[0] for s in SEEDS})
    names=list(nets)+(['dex_vector_A','dex_vector_B'] if collection=='main' else ['direct_dex_vector_A','direct_dex_vector_B'])
    pairfile=WORK/('main_pairs.csv' if collection=='main' else 'custom_pairs.csv')
    rows=list(csv.DictReader(pairfile.open()))
    if smoke:rows=rows[:5]
    # No reference or annotated pose is opened by this program.
    # Static transform is the same protocol-defined rotation used in robot runs.
    transform=np.load(ROOT/'work/expansion/data.npz')['human_to_robot'] if collection=='robot' else None
    wi=int(np.flatnonzero(obs['usage']=='train')[0]);wb=data.infer_shape(obs['points21_m'][wi])
    warm_model=data.model(wb) if collection=='main' else custom_model();backend=Robot() if collection=='robot' else None
    for name in names:
        if name.startswith('direct'):
            kin,opt,seq=make_robot_vector()
            for _ in range(16):seq.retarget((obs['points21_m'][wi,16:]-obs['points21_m'][wi,0])@transform.T)
        else:
            warm=HumanRunner(name,warm_model,data,nets.get(name),wb if collection=='main' else None)
            for _ in range(16):
                r=warm(obs['points21_m'][wi])
                if backend is not None:backend.solve(r['points'][:16]@transform.T)
    times=np.empty((len(rows),len(names),5));predictions={n:[] for n in names};previous=None;setups=[]
    start=time.perf_counter()
    for k,row in enumerate(rows):
        ti=int(row['target_index']);si=int(row['source_index']);ob=obs['points21_m'][si]
        key=(ti,row['source_subject'],row['sequence'])
        if key!=previous:
            setup_start=time.perf_counter();model=data.model(betas[ti]) if collection=='main' else custom_model()
            runners={n:HumanRunner(n,model,data,nets.get(n),betas[ti] if collection=='main' else None) for n in names if not n.startswith('direct')}
            direct={n:make_robot_vector() for n in names if n.startswith('direct')}
            direct_sizes={n:float(np.linalg.norm(kin.forward(np.zeros(kin.dof))[0][16:],axis=1).mean()) for n,(kin,opt,seq) in direct.items()}
            setups.append(dict(first_pair=k,seconds=time.perf_counter()-setup_start));previous=key
        order=list(range(len(names)));order=order[k%len(names):]+order[:k%len(names)]
        for j in order:
            name=names[j];outer=time.perf_counter()
            if name.startswith('direct'):
                kin,opt,seq=direct[name];t=time.perf_counter();scale=1.
                if name.endswith('_B'):scale=direct_sizes[name]/rest_size(data.model(data.infer_shape(ob)))
                opt.scaling=scale;vectors=(ob[16:]-ob[0])@transform.T;prep=time.perf_counter()-t
                t=time.perf_counter();u=seq.retarget(vectors);mapping=time.perf_counter()-t
                t=time.perf_counter();points=kin.forward(u)[0][:16];post=time.perf_counter()-t;robot=0.
            else:
                r=runners[name](ob);prep=r['prep_s'];mapping=r['map_s'];post=r['post_s'];points=r['points'][:16];robot=0.
                if backend is not None:
                    t=time.perf_counter();_,_,points,_=backend.solve(points@transform.T);robot=time.perf_counter()-t
            total=time.perf_counter()-outer;times[k,j]=[prep,mapping,post,robot,total];predictions[name].append(points)
        if k%500==0:print('latency',collection,k,len(rows),round(time.perf_counter()-start,1),flush=True)
    # Post-run replay comparison cannot influence solver inputs or settings.
    replay={}
    for name,values in predictions.items():
        p=WORK/('human_outputs/main' if collection=='main' else 'robot_outputs')/f'{name}.npz'
        z=dict(np.load(p));key='points' if collection=='main' else 'points16'
        assert np.array_equal(z['pair_id'][:len(rows)],np.array([r['pair_id'] for r in rows]))
        replay[name]=float(np.max(np.abs(np.array(values)-z[key][:len(rows),:16])))
    assert max(replay.values())<1e-6,replay
    np.savez_compressed(prefix.with_suffix('.npz'),seconds=times,names=np.array(names),stages=np.array(['preprocess','mapping','postprocess','robot_backend','total_wall']),pair_id=np.array([r['pair_id'] for r in rows]))
    stats={n:{stage:dict(mean=float(v.mean()*1000),p95=float(np.quantile(v,.95)*1000),max=float(v.max()*1000)) for stage,v in zip(['preprocess','mapping','postprocess','robot_backend','total_wall'],times[:,j].T)} for j,n in enumerate(names)}
    dump(prefix.with_suffix('.json'),dict(collection=collection,n=len(rows),smoke=smoke,methods=stats,setup_events=setups,
        threads=1,warmup=16,replay_max_abs_m=replay,output_sha256=sha(prefix.with_suffix('.npz')),code_sha256=sha(Path(__file__)),
        wall_seconds=time.perf_counter()-start,load_average=os.getloadavg(),
        notes='All methods interleaved per single frame, rotating order. Total wall time includes input fitting, conversion, postprocessing and robot backend where applicable; excludes evaluation scores and static model/sequence setup, listed separately. No own training jobs run concurrently. External desktop activity cannot be excluded.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collection',choices=['main','robot'],required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.collection,a.smoke)
