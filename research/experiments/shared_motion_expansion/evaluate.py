"""Full Cartesian-product test evaluation and per-source/target error tables."""
from common import *
from train import load_net,predict,teacher
import csv,time,argparse

def timing(net,norm,d,raw):
    i=int(np.flatnonzero(d['usage']=='test_unseen')[0]);s=d['source'][i:i+1];R=d['world_root_rotation'][i];w=d['world_wrist'][i];observed=s@R.T+w
    l=lengths(d['target_rest'][d['target_group']=='custom']);times=[]
    for n in range(2200):
        t=time.perf_counter_ns();canonical=(observed-w)@R;x=features(canonical,l,raw);t1=time.perf_counter_ns();predict(net,norm,x);t2=time.perf_counter_ns()
        if n>=200:times.append([(t1-t)/1e6,(t2-t1)/1e6,(t2-t)/1e6])
    a=np.array(times)
    return {name:dict(mean_ms=float(a[:,j].mean()),p95_ms=float(np.quantile(a[:,j],.95)),max_ms=float(a[:,j].max())) for j,name in enumerate(['calibration_and_features','network_decode','stage1_total'])}

def evaluate(path):
    d=dict(np.load(OUT/'data.npz'));meta=json.loads(path.with_suffix('.json').read_text());net,norm=load_net(path);raw=meta['raw_input'];name=path.stem
    targetidx=np.flatnonzero(np.isin(d['target_group'],['train','test','aug_test','custom']));si=np.flatnonzero(d['split']=='test');out=OUT/'evaluation';out.mkdir(exist_ok=True)
    pred=[];gt=[];groups=[];perpair=[];geom=[]
    trainl=lengths(d['target_rest'][d['target_group']=='train']);delta=np.sqrt(np.mean(np.log(trainl[:,None]/trainl[None])**2,axis=-1));bins=np.quantile(delta[delta>0],[1/3,2/3])
    for ti in targetidx:
        targets=np.full(len(si),ti);ref=teacher(d,si,targets);p=predict(net,norm,features(d['source'][si],lengths(d['target_rest'][targets]),raw));pred.append(p);gt.append(ref)
        g=reconstruct(dirs(d['source'][si]),lengths(d['target_rest'][targets]));geom.append(g)
        diff=np.sqrt(np.mean(np.log(lengths(d['source'][si])/lengths(d['target_rest'][ti]))**2,axis=-1));db=np.digitize(diff,bins)
        for sid in np.unique(d['subject'][si]):
            mask=d['subject'][si]==sid;m=metrics(p[mask],ref[mask]);m.update(model=name,source_subject=int(sid),target_name=str(d['target_names'][ti]),target_group=str(d['target_group'][ti]),source_usage=str(d['usage'][si[mask]][0]),mean_log_length_distance=float(diff[mask].mean()));perpair.append(m)
        for usage in np.unique(d['usage'][si]):
            for b in range(3):
                mask=(d['usage'][si]==usage)&(db==b)
                if mask.any():groups.append(dict(model=name,usage=str(usage),target_name=str(d['target_names'][ti]),target_group=str(d['target_group'][ti]),morphology_distance_bin=b,**metrics(p[mask],ref[mask])))
    p=np.array(pred);r=np.array(gt);g=np.array(geom)
    summary={}
    for usage in np.unique(d['usage'][si]):
        mask=d['usage'][si]==usage
        for tg in ['train','test','aug_test','custom']:
            tm=d['target_group'][targetidx]==tg;key=f'{usage}_to_{tg}'
            rows=[x for x in perpair if x['source_usage']==usage and x['target_group']==tg]
            summary[key]=dict(micro=metrics(p[tm][:,mask].reshape(-1,16,3),r[tm][:,mask].reshape(-1,16,3)),macro_source_target={k:float(np.mean([z[k] for z in rows])) for k in ['coordinate_rmse_mm','mpjpe_mm','distal_origin_mm','bone_length_mae_mm']},direction_reconstruction=metrics(g[tm][:,mask].reshape(-1,16,3),r[tm][:,mask].reshape(-1,16,3)))
    # Separate genuine cross-person test targets from the same-subject diagnostic cells.
    target_subject=np.array([int(d['target_names'][t].split('_')[-1]) if d['target_group'][t]=='test' else -1 for t in targetidx])
    cross=(d['target_group'][targetidx,None]=='test')&(d['usage'][si][None,:]=='test_unseen')&(target_subject[:,None]!=d['subject'][si][None,:])
    summary['test_unseen_to_other_unseen_person']=dict(micro=metrics(p[cross],r[cross]),direction_reconstruction=metrics(g[cross],r[cross]))
    frame_err=np.linalg.norm((p-r)*1000,axis=-1).mean(-1);worst=np.argsort(frame_err.ravel())[-30:][::-1];failure=[]
    for flat in worst:
        t,k=np.unravel_index(flat,frame_err.shape);failure.append(dict(source_id=str(d['ids'][si[k]]),source_subject=int(d['subject'][si[k]]),target=str(d['target_names'][targetidx[t]]),mpjpe_mm=float(frame_err[t,k])))
    np.savez_compressed(out/f'{name}_predictions.npz',source_indices=si,target_indices=targetidx,prediction_m=p.astype(np.float32),reference_m=r.astype(np.float32),frame_mpjpe_mm=frame_err.astype(np.float32))
    for suffix,rows in [('by_source_target',perpair),('by_morphology_distance',groups)]:
        with (out/f'{name}_{suffix}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(out/f'{name}.json',dict(model=name,summary=summary,worst_cases=failure,morphology_distance_bins_train_only=bins.tolist(),model_hash=sha(path),data_hash=sha(OUT/'data.npz'),timing=timing(net,norm,d,raw),temporal='Unavailable in physical time: local annotations identify sequence and frame but do not identify capture-specific30--90Hz clock. No fabricated velocity/jitter metrics.'))
    print(name,'unseen->custom',summary['test_unseen_to_custom']['micro']['coordinate_rmse_mm'],'unseen->unseen',summary['test_unseen_to_test']['micro']['coordinate_rmse_mm'],flush=True)

if __name__=='__main__':
    for path in sorted((OUT/'models').glob('*.npz')):
        if path.stem.endswith('_pairs'):continue
        evaluate(path)
