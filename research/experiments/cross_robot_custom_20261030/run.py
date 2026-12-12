"""Full frozen-network cross-robot diagnostic; all unseen frames retained."""
from prepare import *
from common import pose_from_rot,features,metrics
from train import load_net,predict
import time,csv
SEEDS=[7,17,27]
def detail(pred,ref,subject):
    result=metrics(pred,ref);result['macro_coordinate_rmse_mm']=float(np.mean([metrics(pred[subject==s],ref[subject==s])['coordinate_rmse_mm'] for s in np.unique(subject)]))
    a=dirs(pred);b=dirs(ref);result['bone_direction_mean_deg']=float(np.rad2deg(np.arccos(np.clip((a*b).sum(-1),-1,1))).mean())
    result['mcp_mpjpe_mm']=float(np.linalg.norm(pred[:,[1,4,7,10,13]]-ref[:,[1,4,7,10,13]],axis=-1).mean()*1000)
    result['by_subject']={str(s):metrics(pred[subject==s],ref[subject==s]) for s in np.unique(subject)}
    return result

def run(name):
    out=OUT/name;cfg=json.loads((out/'protocol.json').read_text());g=dict(np.load(out/'geometry.npz'))
    assert sha(PATHS[name])==cfg['urdf_sha256'] and sha(out/'geometry.npz')==cfg['geometry_sha256']
    assert sha(ROOT/'work/expansion/data.npz')==cfg['data_sha256']
    if (out/'complete.json').exists():raise RuntimeError('Already complete; no rerun/overwrite')
    manifest=dict(protocol_sha256=sha(out/'protocol.json'),run_code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    dump(out/'run_manifest.json',manifest)
    d=dict(np.load(ROOT/'work/expansion/data.npz'));si=np.array(cfg['source_indices']);subject=d['subject'][si];x=d['source'][si];N=len(si)
    m=Model(PATHS[name]);m.set_sites(sites_for(name,m,g['virtual_marker_ratios'],cfg['virtual_markers_authorized']));v=m.validate()
    ref=pose_from_rot(d['world_rotations'][si],g['custom_rest_m']);ctrlref=pose_from_rot(d['world_rotations'][si],g['length_only_control_rest_m'])
    C=g['human_to_robot'];refrobot=ref@C.T;L=g['target_lengths_m'][None]
    nets={};preds={};first={};cost={};robot={};qs={};us={};stats={};maxreplay=0
    for seed in SEEDS:
        p=BASE/f'ours_retrain/models/D_seed{seed}.npz';assert sha(p)==cfg['weights'][str(seed)]
        net,norm=load_net(p);nets[seed]=(net,norm)
        preds[seed]=predict(net,norm,features(x,np.broadcast_to(L,(N,15))))
        first[str(seed)]=dict(custom=detail(preds[seed],ref,subject),length_only_control=detail(preds[seed],ctrlref,subject))
    np.savez_compressed(out/'human_outputs.npz',source_indices=si,source_ids=d['ids'][si],subject=subject,sequence=d['sequence'][si],frame=d['frame'][si],source_canonical_m=x,target_lengths_m=g['target_lengths_m'],custom_rest_m=g['custom_rest_m'],reference_m=ref,length_only_control_reference_m=ctrlref,**{f'prediction_seed{s}_m':preds[s] for s in SEEDS})
    dump(out/'human_metrics.json',first)
    print(name,'human RMSE',[round(first[str(s)]['custom']['coordinate_rmse_mm'],4) for s in SEEDS], 'length-only control',[round(first[str(s)]['length_only_control']['coordinate_rmse_mm'],4) for s in SEEDS],flush=True)
    routes=SEEDS+['reference']
    for key in routes:
        cost[key]=np.zeros((N,5));robot[key]=np.zeros((N,16,3));qs[key]=np.zeros((N,m.n));us[key]=np.zeros((N,len(m.active)));stats[key]=[]
        for k in range(20):m.solve((ref[k] if key=='reference' else preds[key][k])@C.T)
    dump(out/'status.json',dict(stage='robot',completed_frames=0,total_frames=N))
    for i in range(N):
        for key in routes[i%4:]+routes[:i%4]:
            t0=time.perf_counter()
            if key=='reference':
                target=refrobot[i];t1=t2=t3=t0
            else:
                feat=features(x[i:i+1],L);t1=time.perf_counter();native=predict(*nets[key],feat)[0];t2=time.perf_counter();target=native@C.T;t3=time.perf_counter()
                maxreplay=max(maxreplay,float(np.max(abs(native-preds[key][i]))))
            u,q,p,st=m.solve(target);t4=time.perf_counter()
            robot[key][i]=p;qs[key][i]=q;us[key][i]=u;stats[key].append(st)
            cost[key][i]=[t1-t0,t2-t1,t3-t2,t4-t3,t4-t0]
        if (i+1)%250==0 or i+1==N:
            dump(out/'status.json',dict(stage='robot',completed_frames=i+1,total_frames=N));print(name,i+1,'/',N,flush=True)
    assert maxreplay<1e-6
    report={}
    for key in routes:
        target=refrobot if key=='reference' else preds[key]@C.T;st=stats[key];tim=cost[key]*1000
        r=dict(frames=N,input_tracking=detail(robot[key],target,subject),end_to_end=detail(robot[key],refrobot,subject),nonconverged=sum(not a['success'] for a in st),fallback=sum(a['fallback'] for a in st),max_full_limit_violation_rad=max(a['full_limit_violation_rad'] for a in st),max_mimic_residual_rad=float(np.max(abs(qs[key]-(us[key]@m.A.T+m.b)))),latency_ms={k:dict(mean=float(v.mean()),p95=float(np.quantile(v,.95)),max=float(v.max())) for k,v in zip(['preprocess','decode','transform','ik','total'],tim.T)},over_60hz=int((tim[:,4]>1000/60).sum()),over_100hz=int((tim[:,4]>10).sum()))
        err=np.linalg.norm(robot[key]-refrobot,axis=-1).mean(1)*1000;worst=np.argsort(err)[-20:][::-1];r['worst']=[dict(source_id=str(d['ids'][si[k]]),row=int(k),mpjpe_mm=float(err[k]),status=st[k]) for k in worst]
        report[str(key)]=r
        np.savez_compressed(out/f'robot_{key}.npz',source_indices=si,source_ids=d['ids'][si],subject=subject,sequence=d['sequence'][si],frame=d['frame'][si],target_robot_m=target,reference_robot_m=refrobot,prediction_robot_m=robot[key],u=us[key],q_full=qs[key],seconds=cost[key],success=np.array([a['success'] for a in st]),status=np.array([a['status'] for a in st]),nfev=np.array([a['nfev'] for a in st]),fallback=np.array([a['fallback'] for a in st]),limit_active=np.array([a['limit_active'] for a in st]),limit_violation_rad=np.array([a['full_limit_violation_rad'] for a in st]))
        assert r['max_full_limit_violation_rad']<1e-10 and r['max_mimic_residual_rad']<1e-12
    dump(out/'robot_metrics.json',report)
    dump(out/'complete.json',dict(frames=N,routes=[str(s) for s in routes],validation=v,max_single_vs_batch_prediction_difference_m=maxreplay,hashes={p.name:sha(p) for p in out.glob('*.npz')},finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    dump(out/'status.json',dict(stage='complete',completed_frames=N,total_frames=N))
    print(name,'COMPLETE',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--hands',nargs='+',default=['inspire','ability','svh']);a=ap.parse_args()
    for name in a.hands:run(name)
