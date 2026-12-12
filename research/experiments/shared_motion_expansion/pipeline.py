"""Run saved network outputs into one fixed URDF solver, without oracle leakage."""
from common import *
from robot import Robot
from train import load_net,predict
import time,csv,argparse

def solve_run(name,target,reference,si,d,robot,mode='hybrid',stage1_seconds=None):
    out=OUT/'pipeline';out.mkdir(exist_ok=True);path=out/f'{name}.npz'
    if path.exists() and path.with_suffix('.json').exists():
        prior=json.loads(path.with_suffix('.json').read_text())
        assert prior['data_sha256']==sha(OUT/'data.npz') and prior['protocol_sha256']==sha(OUT/'protocol.json')
        assert prior['solver_sha256']==sha(Path(__file__).with_name('robot.py'))
        print('exists',name,flush=True);return
    us=[];qs=[];points=[];statuses=[];t0=time.perf_counter()
    for k,t in enumerate(target):
        u,q,p,status=robot.solve(t,mode=mode);us.append(u);qs.append(q);points.append(p);statuses.append(status)
        if (k+1)%500==0:print(name,k+1,'/',len(si),'seconds',round(time.perf_counter()-t0,1),flush=True)
    p=np.array(points);u=np.array(us);q=np.array(qs)
    if stage1_seconds is None:stage1_seconds=np.zeros((len(si),3))
    seconds=np.array([s['seconds'] for s in statuses]);errors=np.linalg.norm(p-reference,axis=-1).mean(1)*1000
    # actual_in equals predicted_target after the explicit rigid frame conversion. No hidden fitting.
    np.savez_compressed(path,source_indices=si,source_ids=d['ids'][si],subject=d['subject'][si],sequence=d['sequence'][si],frame_index=d['frame'][si],timestamp_seconds=np.full(len(si),np.nan),source_canonical_m=d['source'][si],source_world_root_rotation=d['world_root_rotation'][si],source_world_wrist=d['world_wrist'][si],q_c=dirs(d['source'][si]),custom_to_robot_rotation=d['human_to_robot'],actual_stage1_output_native_m=target@d['human_to_robot'],actual_stage2_input_m=target,stage1_preprocess_seconds=stage1_seconds[:,0],stage1_decode_seconds=stage1_seconds[:,1],stage1_frame_transform_seconds=stage1_seconds[:,2],custom_reference_m=reference,u=u,q_full=q,robot_points_m=p,solver_seconds=seconds,solver_success=np.array([s['success'] for s in statuses]),solver_status=np.array([s['status'] for s in statuses]),solver_nfev=np.array([s['nfev'] for s in statuses]),fallback=np.array([s['fallback'] for s in statuses]),limit_active=np.array([s['limit_active'] for s in statuses]),full_limit_violation_rad=np.array([s['full_limit_violation_rad'] for s in statuses]))
    rows=[]
    for subject in np.unique(d['subject'][si]):
        mask=d['subject'][si]==subject
        rows.append(dict(source_subject=int(subject),usage=str(d['usage'][si[mask]][0]),input_vs_custom_reference=metrics(target[mask],reference[mask]),robot_follow_actual_input=metrics(p[mask],target[mask]),robot_vs_custom_reference=metrics(p[mask],reference[mask])))
    unseen=d['usage'][si]=='test_unseen';nonconvergence=sum(not s['success'] for s in statuses)
    worst=np.argsort(errors)[-30:][::-1]
    report=dict(name=name,solver_mode=mode,frames=len(si),unseen_frames=int(unseen.sum()),input_vs_custom_reference=metrics(target[unseen],reference[unseen]),robot_follow_actual_input=metrics(p[unseen],target[unseen]),robot_vs_custom_reference=metrics(p[unseen],reference[unseen]),by_source_subject=rows,solver_mean_ms=float(seconds.mean()*1000),solver_p95_ms=float(np.quantile(seconds,.95)*1000),solver_max_ms=float(seconds.max()*1000),nonconverged_frames=nonconvergence,fallback_frames=sum(s['fallback'] for s in statuses),limit_active_frames=sum(s['limit_active'] for s in statuses),max_full_limit_violation_rad=max(s['full_limit_violation_rad'] for s in statuses),worst_cases=[dict(source_id=str(d['ids'][si[k]]),mpjpe_mm=float(errors[k]),solver_status=statuses[k]) for k in worst],code_sha256=sha(Path(__file__)),solver_sha256=sha(Path(__file__).with_name('robot.py')),protocol_sha256=sha(OUT/'protocol.json'),stage2_amendment_sha256=sha(OUT/'stage2_protocol_amendment.json'),data_sha256=sha(OUT/'data.npz'),timestamp_note='No capture-specific physical clock in local data; NaN is explicitly unavailable. Main IK is independent-frame, not velocity-constrained playback.')
    full_seconds=seconds+stage1_seconds.sum(1)
    report['full_chain_mean_ms']=float(full_seconds.mean()*1000);report['full_chain_p95_ms']=float(np.quantile(full_seconds,.95)*1000);report['full_chain_max_ms']=float(full_seconds.max()*1000)
    dump(path.with_suffix('.json'),report)
    print(name,'end2end RMSE',report['robot_vs_custom_reference']['coordinate_rmse_mm'],'nonconvergence',nonconvergence,flush=True)

def main():
    d=dict(np.load(OUT/'data.npz'));r=Robot();si=np.flatnonzero(d['split']=='test');R=d['human_to_robot'];ci=int(np.flatnonzero(d['target_group']=='custom')[0]);ref=pose_from_rot(d['world_rotations'][si],d['target_rest'][ci])@R.T
    # Model path reads only stored stage1 predictions; no theta/reference ever passed to solver.
    for group in ['A','D','E']:
        for seed in [7,17,27]:
            name=f'{group}_seed{seed}';z=np.load(OUT/'evaluation'/f'{name}_predictions.npz');assert np.array_equal(z['source_indices'],si)
            row=int(np.flatnonzero(z['target_indices']==ci)[0]);saved=z['prediction_m'][row].astype(float)
            net,norm=load_net(OUT/'models'/f'{name}.npz');l=np.broadcast_to(lengths(d['target_rest'][ci]),(1,15));target=[];costs=[]
            for i in si:
                root=d['world_root_rotation'][i];wrist=d['world_wrist'][i];observed=d['source'][i:i+1]@root.T+wrist
                t0=time.perf_counter();canonical=(observed-wrist)@root;x=features(canonical,l,group=='E');t1=time.perf_counter();y=predict(net,norm,x)[0];t2=time.perf_counter();target.append(y@R.T);t3=time.perf_counter();costs.append([t1-t0,t2-t1,t3-t2])
            target=np.array(target);assert np.max(abs(target@R-saved))<1e-7
            solve_run(name,target,ref,si,d,r,stage1_seconds=np.array(costs))
    solve_run('oracle_custom',ref,ref,si,d,r)
    # Geometric Vector-style baselines, not claimed to reproduce official dex package.
    # Same calibrated source xyz and target skeleton information; no source theta/beta.
    source=d['source'][si];source_l=lengths(source);target_l=lengths(d['target_rest'][ci])
    train_source=d['source'][d['split']=='train'];fixed=float(np.median(target_l/lengths(train_source)))
    direct_fixed=source*fixed@R.T
    direct_auto=reconstruct(dirs(source),np.broadcast_to(target_l,source_l.shape))@R.T
    solve_run('direct_vector_fixed_scale',direct_fixed,ref,si,d,r,mode='vector')
    solve_run('direct_vector_automatic_edge_scale',direct_auto,ref,si,d,r,mode='vector')
    dump(OUT/'pipeline/direct_baseline_definition.json',dict(fixed_scale=fixed,fixed_scale_estimated_on='all train only',automatic='per edge target_length / observed_source_length',solver='same Robot instance, vector-only objective; explicit geometric Vector-style baseline, not official DexPilot or dex-retargeting reproduction',input_information='source calibrated16-point skeleton + fixed known target rest geometry; no test theta/beta to online solver'))
if __name__=='__main__':main()
