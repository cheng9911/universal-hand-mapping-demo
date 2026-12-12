"""Offline reference/metrics. This module is never imported by online runners."""
import runtime
from human_model import *
from common import dump,sha,lengths,dirs,pose_from_rot,FINGERS
import csv,json,argparse
WORK=runtime.WORK


def per_frame(pred,ref,source_rest,target_rest):
    pred=pred[:,:16];delta=(pred-ref)*1000;distance=np.linalg.norm(delta,axis=-1)
    lp=lengths(pred);lr=lengths(ref)
    cos=(dirs(pred)*dirs(ref)).sum(-1)
    angle=np.degrees(np.arccos(np.clip(cos,-1,1)))
    # Normalize each skeleton by its total bone length; dimensionless.
    pn=pred/np.maximum(lp.sum(1)[:,None,None],1e-12)
    rn=ref/lr.sum(1)[:,None,None]
    ratio=lengths(target_rest)/lengths(source_rest)
    return dict(coordinate_mse_mm2=(delta**2).mean((1,2)),
        mpjpe_mm=distance.mean(1),distal_origin_mm=distance[:,TIP_PARENTS].mean(1),
        bone_direction_degrees=angle.mean(1),normalized_skeleton_mpjpe=np.linalg.norm(pn-rn,axis=-1).mean(1),
        bone_length_mae_mm=np.abs(lp-lr).mean(1)*1000,
        morphology_relative_length_rms=np.sqrt(((ratio-1)**2).mean(1)),
        **{f'{f}_mpjpe_mm':distance[:,1+3*k:4+3*k].mean(1) for k,f in enumerate(FINGERS)})


def aggregate(z,m,mask):
    n=int(mask.sum());valid=np.isfinite(m['mpjpe_mm'])&mask
    result=dict(n=n,finite_output_n=int(valid.sum()),nonfinite_output_n=int((mask&~valid).sum()),
                failed_n=int(z['failed'][mask].sum()),fallback_n=int(z['fallback'][mask].sum()),
                failure_rate=float(z['failed'][mask].mean()),fallback_rate=float(z['fallback'][mask].mean()))
    for k,v in m.items():
        if k!='coordinate_mse_mm2':result[k]=float(v[valid].mean()) if valid.any() else None
    result['coordinate_rmse_mm']=float(np.sqrt(m['coordinate_mse_mm2'][valid].mean())) if valid.any() else None
    result['p95_frame_mpjpe_mm']=float(np.quantile(m['mpjpe_mm'][valid],.95)) if valid.any() else None
    result['max_frame_mpjpe_mm']=float(m['mpjpe_mm'][valid].max()) if valid.any() else None
    for k in ['prep_s','map_s','post_s','total_s']:
        v=z[k][mask]*1000
        result[k.replace('_s','_ms')]={'mean':float(v.mean()),'p95':float(np.quantile(v,.95)),'max':float(v.max())}
    result['status_counts']={str(k):int((z['status'][mask]==k).sum()) for k in np.unique(z['status'][mask])}
    return result


def run(collection):
    path=WORK/'human_outputs'/collection;out=WORK/'analysis'/collection;out.mkdir(parents=True,exist_ok=True)
    d=dict(np.load(ROOT/'work/expansion/data.npz'));results={};frame_results={}
    for file in sorted(path.glob('*.npz')):
        z=dict(np.load(file));si=z['source_index'];ti=z['target_index']
        assert np.array_equal(z['source_id'],d['ids'][si])
        assert np.array_equal(z['target_id'],d['target_names'][ti])
        ref=pose_from_rot(d['world_rotations'][si],d['target_rest'][ti])
        m=per_frame(z['points'],ref,d['rest'][si],d['target_rest'][ti]);frame_results[file.stem]=m
        micro=aggregate(z,m,np.ones(len(si),bool));matrix={}
        for s,t in sorted(set(zip(z['source_subject'],z['target_subject']))):
            mask=(z['source_subject']==s)&(z['target_subject']==t)
            matrix[f'{s}->{t}']=aggregate(z,m,mask)
        macro={k:float(np.mean([v[k] for v in matrix.values()])) for k in ['coordinate_rmse_mm','mpjpe_mm','distal_origin_mm','bone_direction_degrees','bone_length_mae_mm','normalized_skeleton_mpjpe','failure_rate']}
        bins={}
        for low,high in [(0,.05),(.05,.1),(.1,.2),(.2,float('inf'))]:
            mask=(m['morphology_relative_length_rms']>=low)&(m['morphology_relative_length_rms']<high)
            if mask.any():bins[f'{low}-{high}']=aggregate(z,m,mask)
        # Preserve all reference rows and all outputs, including failure rows.
        np.savez_compressed(out/f'{file.stem}_reference_metrics.npz',pair_id=z['pair_id'],reference16=ref,**m)
        results[file.stem]=dict(micro=micro,macro_equal_source_target_pairs=macro,source_target=matrix,
                               morphology_bins=bins,output_sha256=sha(file))
    names=list(results)
    if names:
        z=dict(np.load(path/f'{names[0]}.npz'))
        worst=set()
        for m in frame_results.values():worst.update(np.argsort(m['mpjpe_mm'])[-20:].tolist())
        rows=[]
        for i in sorted(worst):
            row={k:z[k][i].item() for k in ['pair_id','source_id','source_subject','sequence','frame','target_id','target_subject']}
            row.update({name+'_mpjpe_mm':float(frame_results[name]['mpjpe_mm'][i]) for name in names});rows.append(row)
        with (out/'same_sample_hard_cases.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(out/'summary.json',dict(collection=collection,methods=results,
        notes=['Reference uses offline same-pose target FK. It is absent from online runner.',
               'Macro is arithmetic mean over source-subject × target-subject cells; not pooled frames.',
               'Nonfinite results retained with explicit counts. Numeric metrics describe finite outputs if any occur.',
               'Normalized skeleton error divides each skeleton by total length of all 15 bones.',
               'Teacher/FK reference agreement does not establish grasp or contact success.',
               'Preparation/timing runs may have concurrent machine load; dedicated latency verification required.']))
    print(json.dumps({n:r['micro']['coordinate_rmse_mm'] for n,r in results.items()},indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--collection',default='main');a=ap.parse_args();run(a.collection)
