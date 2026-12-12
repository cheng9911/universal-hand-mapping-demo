"""Frozen synthetic intervention; no pose/reference access during inference."""
from run_human_comparison import *


def run(method):
    import torch
    torch.set_num_threads(1);root=WORK/'control';out=root/'outputs';out.mkdir(exist_ok=True)
    file=out/f'{method}.npz'
    if (out/f'{method}.json').exists():return
    cfg=json.loads((root/'freeze.json').read_text())
    assert all(sha(root/k)==v for k,v in cfg['sha256'].items())
    obs=dict(np.load(root/'observations.npz'));rows=list(csv.DictReader((root/'pairs.csv').open()))
    z=np.load(WORK/'native_target_betas.npz');betas=dict(zip(z['target_index'],z['beta']));data=ManoData()
    models={ti:data.model(b) for ti,b in betas.items()};records=[];checkpoint=None
    if method.startswith('ours'):
        seed=int(method.rsplit('seed',1)[1]);net,norm=load_net(WORK/f'ours_retrain/models/D_seed{seed}.npz')
    elif method.startswith('s2h'):
        from s2h_online import S2HOnline,load_completed
        seed=int(method.rsplit('seed',1)[1]);net,checkpoint=load_completed(seed)
        runners={ti:S2HOnline(net,betas[ti],data) for ti in sorted({int(r['target_index']) for r in rows})}
    start=time.perf_counter()
    for k,row in enumerate(rows):
        i=int(row['source_index']);ti=int(row['target_index']);points=obs['points21_m'][i]
        if method.startswith('ours'):result=ours_call(net,norm,points,lengths(models[ti].rest))
        elif method.startswith('dex'):
            scale=1.;extra=0.
            if method.endswith('_B'):
                t=time.perf_counter();scale=rest_size(models[ti])/rest_size(data.model(data.infer_shape(points)));extra=time.perf_counter()-t
            solver=DexVector(models[ti],scale);result=solver(points);result['prep_s']+=extra
        else:
            runners[ti].reset();result=runners[ti](points)
        records.append(result)
        if k%1000==0:print(method,'control',k,len(rows),'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    fields={k:np.array([r[k] for r in records]) for k in records[0]}
    fields['total_s']=fields['prep_s']+fields['map_s']+fields['post_s']
    for key in ['pair_id','source_id','target_id']:fields[key]=np.array([r[key] for r in rows])
    for key in ['source_index','source_subject','target_index','target_subject','motion_id','motion_source_index']:fields[key]=np.array([int(r[key]) for r in rows])
    fields['input21']=obs['points21_m'][fields['source_index']]
    np.savez_compressed(file,**fields)
    dump(out/f'{method}.json',dict(n=len(rows),method=method,checkpoint=checkpoint,output_sha256=sha(file),
        control_protocol_sha256=sha(root/'freeze.json'),wall_seconds=time.perf_counter()-start,
        input_policy='No reference or source pose opened by runner. State reset per independent synthetic observation.'))


def analyze():
    root=WORK/'control';ref=np.load(root/'references.npz');report={}
    for p in sorted((root/'outputs').glob('*.npz')):
        z=dict(np.load(p));assert np.array_equal(z['pair_id'],ref['pair_id'])
        pred=z['points'][:,:16];truth=ref['reference16'];accuracy=np.sqrt(((pred-truth)*1000)**2).mean() # aggregate below uses coordinate RMSE
        cells=[]
        for motion in np.unique(z['motion_id']):
            for target in np.unique(z['target_subject']):
                mask=(z['motion_id']==motion)&(z['target_subject']==target);assert mask.sum()==5
                values=pred[mask];center=values.mean(0)
                cells.append(dict(motion_id=int(motion),target_subject=int(target),
                    consistency_coordinate_rms_mm=float(np.sqrt(np.mean(((values-center)*1000)**2))),
                    reference_coordinate_rmse_mm=float(np.sqrt(np.mean(((values-truth[mask])*1000)**2)))))
        report[p.stem]=dict(n=len(pred),synthetic_source_shapes=5,motions=200,
            coordinate_rmse_mm=float(np.sqrt(np.mean(((pred-truth)*1000)**2))),mpjpe_mm=float(np.linalg.norm((pred-truth)*1000,axis=-1).mean()),
            mean_consistency_coordinate_rms_mm=float(np.mean([r['consistency_coordinate_rms_mm'] for r in cells])),
            failed_n=int(z['failed'].sum()),cells=cells)
    dump(root/'summary.json',dict(methods=report,interpretation='Low source-shape variation is useful only together with low reference error. Independent synthetic pose intervention, not temporal tracking or new real subjects.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method');p.add_argument('--analyze',action='store_true');a=p.parse_args()
    if a.analyze:analyze()
    else:run(a.method)
