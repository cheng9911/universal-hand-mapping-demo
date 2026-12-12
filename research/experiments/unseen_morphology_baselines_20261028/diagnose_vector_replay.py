"""Controlled diagnostics only; no teacher pose enters the solver.

Replay the complete affected sequence from its normal reset. Historical
outputs are compared after calls, never used as initialization in this test.
"""
from run_human_comparison import *
import torch,hashlib


def fingerprint(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def run(tag,repeats=3,trace=False,wrapper=False,components=False,link_order=None):
    torch.set_num_threads(1)
    path=WORK/'replay_investigation'/tag;path.mkdir(parents=True,exist_ok=False)
    z=dict(np.load(WORK/'human_outputs/main/dex_vector_A.npz'))
    observed=dict(np.load(WORK/'observations21.npz'));native=dict(np.load(WORK/'native_target_betas.npz'))
    beta=dict(zip(native['target_index'],native['beta']))[26]
    ids=np.flatnonzero((z['target_index']==26)&(z['sequence']=='test/Capture1/ROM04_LT_Occlusion')&(z['source_subject']==z['source_subject'][14916]))
    assert len(ids)==151 and ids[0]==14824
    assert np.array_equal(z['input21'][ids],observed['points21_m'][z['source_index'][ids]])
    data=ManoData();summaries=[]
    if wrapper:from benchmark_latency import HumanRunner
    for repeat in range(repeats):
        model=data.model(beta);solver=DexVector(model) if not wrapper else HumanRunner('dex_vector_A',model,data)
        native_solver=solver if not wrapper else solver.solver
        if link_order:
            # Causal probe only, never used by formal runners: hold the cache
            # permutation fixed while changing the process hash seed.
            opt=native_solver.optimizer;names=link_order.split(',')
            assert set(names)==set(opt.computed_link_names)
            opt.computed_link_names=names
            opt.origin_link_indices=torch.tensor([names.index(n) for n in opt.origin_link_names])
            opt.task_link_indices=torch.tensor([names.index(n) for n in opt.task_link_names])
            opt.computed_link_indices=opt.get_link_indices(names)
        frames=[];callbacks=[];raw=[];points=[];component_records=[]
        for i in ids:
            if trace and i==14916:
                original=native_solver.optimizer.get_objective_function
                def factory(*args):
                    fun=original(*args)
                    def call(x,grad):
                        if components and not component_records:
                            native_matmul=np.matmul
                            def capture(a,b,*v,**kw):
                                out=native_matmul(a,b,*v,**kw)
                                if np.shape(a)==(6,1,3) and np.shape(b)==(6,3,45):
                                    component_records.append(dict(link_names=np.array(native_solver.optimizer.computed_link_names),callback_index=len(callbacks),x=x.copy(),grad_pos=a.copy(),jacobians=b.copy(),product=out.copy(),a_stride=a.strides,b_stride=b.strides,a_alignment=a.ctypes.data%64,b_alignment=b.ctypes.data%64,out_alignment=out.ctypes.data%64))
                                return out
                            np.matmul=capture
                            try:value=fun(x,grad)
                            finally:np.matmul=native_matmul
                        else:value=fun(x,grad)
                        callbacks.append(dict(x=x.copy(),grad=grad.copy(),value=value,points=native_solver.robot.points.copy()))
                        return value
                    return call
                native_solver.optimizer.get_objective_function=factory
            r=solver(observed['points21_m'][z['source_index'][i]])
            raw.append(r['raw_q']);points.append(r['points'])
            frames.append(dict(row=int(i),nfev=r['nfev'],old_nfev=int(z['nfev'][i]),objective=r['objective'],old_objective=float(z['objective'][i]),raw_max_diff_rad=float(abs(r['raw_q']-z['raw_q'][i]).max()),points_max_diff_m=float(abs(r['points']-z['points'][i]).max())))
            if trace and i==14916:native_solver.optimizer.get_objective_function=original
        np.savez_compressed(path/f'repeat{repeat}.npz',rows=ids,raw_q=np.array(raw),points=np.array(points))
        if callbacks:
            np.savez_compressed(path/f'callbacks{repeat}.npz',x=np.array([c['x'] for c in callbacks]),value=np.array([c['value'] for c in callbacks]),points=np.array([c['points'] for c in callbacks]),grad=np.array([c['grad'] if len(c['grad']) else np.full(45,np.nan) for c in callbacks]),grad_requested=np.array([bool(len(c['grad'])) for c in callbacks]))
        if component_records:np.savez_compressed(path/f'components{repeat}.npz',**component_records[0])
        summary=dict(repeat=repeat,computed_link_names=native_solver.optimizer.computed_link_names,geometry_sha256={k:fingerprint(getattr(model,k)) for k in ['rest','tips','pose_dirs','weights']},frames=frames)
        summaries.append(summary)
        differences=[f for f in frames if f['raw_max_diff_rad']>0]
        print(tag,repeat,'first',differences[:1],'max_m',max(f['points_max_diff_m'] for f in frames),flush=True)
    import os
    dump(path/'summary.json',dict(tag=tag,trace=trace,wrapper=wrapper,diagnostic_cache_order_override=link_order,pythonhashseed=os.environ.get('PYTHONHASHSEED'),repeats=summaries,source='Exact original observation and normal zero/previous reset; no restored historical q.',torch=torch.__version__,numpy=np.__version__))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag');ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--trace',action='store_true');ap.add_argument('--wrapper',action='store_true');ap.add_argument('--components',action='store_true');ap.add_argument('--link-order');a=ap.parse_args();run(a.tag,a.repeats,a.trace,a.wrapper,a.components,a.link_order)
