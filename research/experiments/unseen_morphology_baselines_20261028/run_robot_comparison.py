"""Separate robot-chain evaluation; errors have distinct, nonadditive meanings."""
from robot_adapter import *
from common import pose_from_rot,dump,sha
import csv,time,argparse


def run(method):
    import torch
    torch.set_num_threads(1);out=WORK/'robot_outputs';out.mkdir(exist_ok=True);p=out/f'{method}.npz';meta=out/f'{method}.json'
    if meta.exists():assert sha(p)==json.loads(meta.read_text())['output_sha256'];return
    d=dict(np.load(ROOT/'work/expansion/data.npz'));obs=dict(np.load(WORK/'observations21.npz'))
    pairs=list(csv.DictReader((WORK/'custom_pairs.csv').open()));si=np.array([int(r['source_index']) for r in pairs]);ti=np.array([int(r['target_index']) for r in pairs])
    references=pose_from_rot(d['world_rotations'][si],d['target_rest'][ti]);transform=d['human_to_robot']
    assert abs(transform.T@transform-np.eye(3)).max()<1e-10
    goals=references@transform.T;backend=Robot();direct=method.startswith('direct_dex')
    if not direct and method!='reference_custom':
        human_file=WORK/f'human_outputs/custom/{method}.npz';human=dict(np.load(human_file))
        assert np.array_equal(human['source_id'],obs['source_id'][si]);targets=human['points'][:,:16]@transform.T
        human_time=human['total_s'];human_errors=np.linalg.norm(human['points'][:,:16]-references,axis=-1).mean(1)*1000
    elif not direct:targets=goals;human_time=np.zeros(len(si));human_errors=np.zeros(len(si))
    records=[];previous=None;data=ManoData();start=time.perf_counter()
    for row_index,(i,row) in enumerate(zip(si,pairs)):
        reference=goals[row_index]
        if direct:
            key=(row['source_subject'],row['sequence'])
            if key!=previous:
                kin,opt,seq=make_robot_vector();previous=key
                pzero=kin.forward(np.zeros(kin.dof))[0];target_size=np.linalg.norm(pzero[16:]-pzero[0],axis=1).mean()
            t=time.perf_counter();ob=obs['points21_m'][i];scale=1.
            if method.endswith('_B'):scale=target_size/rest_size(data.model(data.infer_shape(ob)))
            opt.scaling=scale;vectors=(ob[16:]-ob[0])@transform.T;pre=time.perf_counter()-t
            t=time.perf_counter();u=seq.retarget(vectors);mapping=time.perf_counter()-t
            t=time.perf_counter();points,full=kin.forward(u);post=time.perf_counter()-t
            status=int(opt.opt.last_optimize_result());actual_target=vectors*scale
            track=float(np.linalg.norm(points[16:]-points[0]-actual_target,axis=1).mean()*1000)
            raw=seq.last_qpos.copy();nfev=int(opt.opt.get_numevals());fail=status<0
            violation=float(max(np.max(backend.full_lo-full),np.max(full-backend.full_hi),0))
            stage1=np.nan;stage1_time=0.;limit=bool(np.any(np.minimum(u-backend.lo,backend.hi-u)<1e-5))
            target16=np.full((16,3),np.nan)
        else:
            t=time.perf_counter();target16=targets[row_index].copy();pre=time.perf_counter()-t
            u,full,points,result=backend.solve(target16)
            mapping=result['seconds'];post=0.;status=result['status'];fail=not result['success'];nfev=result['nfev']
            track=result['tracking_mpjpe_mm'];violation=result['full_limit_violation_rad'];limit=result['limit_active']
            raw=u.copy();actual_target=np.full((5,3),np.nan);stage1=float(human_errors[row_index]);stage1_time=float(human_time[row_index]);scale=1.
        # Explicitly inspect each original mimic relation, not merely motor limits.
        joint_names=[j['name'] for j in backend.joints];mimic=[]
        for j,joint in enumerate(backend.joints):
            if joint['mimic']:
                m=joint['mimic'];mimic.append(abs(full[j]-m['multiplier']*full[joint_names.index(m['joint'])]-m['offset']))
        error=(points[:16]-reference)*1000
        records.append(dict(active_q=u,raw_active_q=raw,full_q=full,points16=points[:16],
            reference16=reference,backend_input16=target16,backend_input_vectors5=actual_target,
            human_error_mpjpe_mm=stage1,backend_tracking_mm=track,end_to_end_mpjpe_mm=float(np.linalg.norm(error,axis=1).mean()),
            end_to_end_coordinate_mse_mm2=float((error**2).mean()),
            human_stage_s=stage1_time,robot_preprocess_s=pre,robot_mapping_s=mapping,robot_postprocess_s=post,
            total_s=stage1_time+pre+mapping+post,status=status,failed=fail,
            fallback=bool(status<0) if direct else result['fallback'],nfev=nfev,limit_active=limit,
            full_limit_violation_rad=violation,mimic_residual_rad=float(max(mimic,default=0)),scaling=scale))
        if row_index%500==0:print(method,'robot',row_index,len(si),'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    fields={k:np.array([r[k] for r in records]) for k in records[0]}
    for key in ['pair_id','source_id','sequence','target_id']:fields[key]=np.array([r[key] for r in pairs])
    for key in ['source_index','source_subject','frame','target_index']:fields[key]=np.array([int(r[key]) for r in pairs])
    fields['input21']=obs['points21_m'][si];fields['human_to_robot']=transform
    np.savez_compressed(p,**fields)
    dump(meta,dict(n=len(si),method=method,output_sha256=sha(p),code_sha256=sha(Path(__file__)),
        route='source21 -> official Vector -> original coupled robot' if direct else ('reference Custom -> common robot backend' if method=='reference_custom' else 'source21 -> human Custom mapper -> common robot backend'),
        tracking_metric='Mean Euclidean error of five scaled wrist-tip vectors' if direct else 'MPJPE of16 actual input origins',
        stage1_metric='Not applicable for direct robot route; see independent human main experiment' if direct else 'Human Custom MPJPE relative to offline same-pose FK',
        end_metric='Same16 robot-frame reference Custom origins for every route; not the oracle robot output',
        solver='Native Vector defaults, coupled active-variable FK, previous state/LP0.1 per sequence' if direct else 'Frozen historical hybrid positions+bone vectors, LS max40, independent-frame initialization; no assumed dt',
        native_limit_margin='Vector upstream epsilon1e-3 retained and violations reported' if direct else 'Original exact intersection of active/passive bounds',
        human_result_sha256=None if direct or method=='reference_custom' else sha(human_file),
        wall_seconds=time.perf_counter()-start))


def analyze():
    results={};out=WORK/'robot_outputs'
    for p in out.glob('*.npz'):
        z=dict(np.load(p));result={}
        for s in ['micro']+[str(s) for s in np.unique(z['source_subject'])]:
            mask=np.ones(len(z['source_subject']),bool) if s=='micro' else z['source_subject']==int(s)
            value=dict(n=int(mask.sum()),end_to_end_coordinate_rmse_mm=float(np.sqrt(z['end_to_end_coordinate_mse_mm2'][mask].mean())))
            for key in ['human_error_mpjpe_mm','backend_tracking_mm','end_to_end_mpjpe_mm']:
                a=z[key][mask];value[key]=float(a.mean()) if np.isfinite(a).all() else None
            value.update(failed_n=int(z['failed'][mask].sum()),fallback_n=int(z['fallback'][mask].sum()),limit_active_n=int(z['limit_active'][mask].sum()),
                max_full_limit_violation_rad=float(z['full_limit_violation_rad'][mask].max()),max_mimic_residual_rad=float(z['mimic_residual_rad'][mask].max()),
                total_mean_ms=float(z['total_s'][mask].mean()*1000),total_p95_ms=float(np.quantile(z['total_s'][mask],.95)*1000),total_max_ms=float(z['total_s'][mask].max()*1000))
            result[s]=value
        results[p.stem]=result
    dump(out/'summary.json',dict(methods=results,warning='Stage errors use different targets/units of aggregation and must not be added. Composite stage timings require dedicated end-to-end latency confirmation.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--method');ap.add_argument('--analyze',action='store_true');a=ap.parse_args()
    if a.analyze:analyze()
    else:run(a.method)
