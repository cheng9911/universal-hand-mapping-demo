"""Frozen, observation-only runners; reference construction is a separate step."""
import runtime
from dex_adapter import *
from common import features,lengths
from train import load_net,predict
import csv,argparse,json,platform,subprocess

CODE=Path(__file__).resolve().parent


def freeze():
    path=WORK/'vector_ours_protocol.json'
    files=['dex_adapter.py','target_models.py','human_model.py','run_human_comparison.py']
    cfg=dict(version=1,active_methods=['ours','dex-retargeting Vector','Semantics2Hands'],
        postponed='DexPilot per explicit user request',scope='Vector and ours only; S2H training-data decision pending',
        vector=dict(upstream_commit='3f56141bc8bd2760d5e452e382937269554ebb21',
            variants={'A':'API default scalar 1.0','B':'mean static wrist-to-five-surface-tip target/source length ratio'},
            source_geometry='Infer beta from current observed wrist/MCP coordinates only; no annotated beta/pose input',
            vectors='wrist to five exact LBS surface tips',huber_beta=.02,norm_delta=.004,
            ftol_abs=1e-6,lowpass_alpha=.1,initialization='zero, then previous raw solution',
            reset='new optimizer and LPFilter at each source sequence and target',
            limits='axis-angle component box [-pi,pi] plus upstream 1e-3 numerical margin; full SO(3)',
            original_gradient_discrepancy_preserved=True),
        ours=dict(group='D',seeds=[7,17,27],input='first16 observed origins + target bone lengths',
            checkpoint_selection='frozen inherited validation protocol'),
        evaluation=dict(threads=1,precision='upstream float32 target/q; float64 human FK',
            order='all methods interleaved per frame, rotating order deterministically',
            warmup='16 repeats on training observation and training target; discarded states',
            timing='preprocessing, mapping, output FK separately; all single-frame, includes dynamic scale estimation',
            clock='perf_counter; no physical capture time inferred',failures='preserve all, negative NLopt status marked failure; no sample deletion'),
        inputs_sha256={p:sha(WORK/p) for p in ['data_freeze.json','observations21.npz','native_target_betas.npz','main_pairs.csv','self_diagnostic_pairs.csv']},
        code_sha256={p:sha(CODE/p) for p in files},
        model_sha256={f'D_seed{s}':sha(WORK/f'ours_retrain/models/D_seed{s}.npz') for s in [7,17,27]},
        hardware=platform.processor(),python=platform.python_version())
    if path.exists():assert json.loads(path.read_text())==cfg,'Frozen config changed'
    else:dump(path,cfg)
    return cfg


def ours_call(net,norm,obs,target_length):
    t=time.perf_counter();x=features(obs[None,:16],target_length[None]);prep=time.perf_counter()-t
    t=time.perf_counter();p=predict(net,norm,x)[0];mapping=time.perf_counter()-t
    return dict(points=p,raw_q=np.full(45,np.nan),q=np.full(45,np.nan),status=1,
        failed=not np.isfinite(p).all(),fallback=False,objective=np.nan,nfev=0,
        prep_s=prep,map_s=mapping,post_s=0.)


def run(collection):
    import torch
    torch.set_num_threads(1);cfg=freeze()
    outdir=WORK/'human_outputs'/collection;outdir.mkdir(parents=True,exist_ok=True)
    if (outdir/'complete.json').exists():
        z=json.loads((outdir/'complete.json').read_text())
        assert all(sha(outdir/k)==v for k,v in z['outputs_sha256'].items());print('Verified complete',collection);return
    # Materialize once. Repeated NPZ indexing returns new whole arrays; views
    # retained during serialization would otherwise retain thousands of copies.
    obs=dict(np.load(WORK/'observations21.npz'));geo=np.load(WORK/'target_geometry.npz')
    nb=np.load(WORK/'native_target_betas.npz');betas=dict(zip(nb['target_index'],nb['beta']))
    pairs=list(csv.DictReader((WORK/f'{collection}_pairs.csv').open()))
    data=ManoData();nets={f'ours_seed{s}':load_net(WORK/f'ours_retrain/models/D_seed{s}.npz') for s in [7,17,27]}
    names=list(nets)+['dex_vector_A','dex_vector_B'];results={k:[] for k in names};scales=[]
    # Warm-up uses training observations only and creates no reusable test state.
    training=np.flatnonzero(obs['usage']=='train');wi=int(training[0])
    wb=data.infer_shape(obs['points21_m'][wi]);wm=data.model(wb);warm=DexVector(wm)
    for _ in range(16):
        warm(obs['points21_m'][wi])
        for net,norm in nets.values():ours_call(net,norm,obs['points21_m'][wi],lengths(wm.rest))
    previous=None;t0=time.perf_counter()
    for k,row in enumerate(pairs):
        i=int(row['source_index']);ti=int(row['target_index']);ob=obs['points21_m'][i]
        assert str(obs['source_id'][i])==row['source_id']
        key=(ti,row['source_subject'],row['sequence'])
        if key!=previous:
            model=data.model(betas[ti]);solvers={n:DexVector(model) for n in names[-2:]}
            tlength=lengths(model.rest);target_size=rest_size(model);previous=key
        scale=1.
        order=names[k%len(names):]+names[:k%len(names)]
        frame_results={}
        for name in order:
            if name in nets:r=ours_call(*nets[name],ob,tlength)
            else:
                extra=0.
                if name.endswith('_B'):
                    start=time.perf_counter();beta=data.infer_shape(ob)
                    scale=target_size/rest_size(data.model(beta))
                    solvers[name].optimizer.scaling=scale;extra=time.perf_counter()-start
                r=solvers[name](ob);r['prep_s']+=extra
            frame_results[name]=r
        scales.append(scale)
        for name in names:results[name].append(frame_results[name])
        if k%500==0:print(collection,k,len(pairs),'elapsed_s',round(time.perf_counter()-t0,1),flush=True)
    common=dict(pair_id=np.array([r['pair_id'] for r in pairs]),source_index=np.array([int(r['source_index']) for r in pairs]),
        source_id=np.array([r['source_id'] for r in pairs]),source_subject=np.array([int(r['source_subject']) for r in pairs]),
        sequence=np.array([r['sequence'] for r in pairs]),frame=np.array([int(r['frame']) for r in pairs]),
        target_index=np.array([int(r['target_index']) for r in pairs]),target_id=np.array([r['target_id'] for r in pairs]),
        target_subject=np.array([int(r['target_subject']) for r in pairs]),
        input21=np.array([obs['points21_m'][int(r['source_index'])] for r in pairs]))
    for name,rows in results.items():
        fields={k:np.array([r[k] for r in rows]) for k in rows[0]}
        fields['total_s']=fields['prep_s']+fields['map_s']+fields['post_s']
        fields['scaling']=np.array(scales) if name.endswith('_B') else np.ones(len(pairs))
        np.savez_compressed(outdir/f'{name}.npz',**common,**fields)
    dump(outdir/'complete.json',dict(n=len(pairs),methods=names,wall_seconds=time.perf_counter()-t0,
        protocol_sha256=sha(WORK/'vector_ours_protocol.json'),outputs_sha256={p.name:sha(p) for p in outdir.glob('*.npz')},
        references='Not read by this online runner; attached by separate evaluation script',
        note='Raw q and filtered q stored. Ours output is positions, not full MANO pose; q and objective intentionally NaN.'))
    print('Complete',collection,len(pairs),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--collection',choices=['main','self_diagnostic'],default='main');a=ap.parse_args();run(a.collection)
