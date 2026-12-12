"""Full frozen-decoder/IK replay across four hands; all routes measured together."""
from pathlib import Path
import sys,json,time,os,platform,subprocess,argparse
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/cross_robot_custom_20261030'))
from prepare import Model,sites_for,PATHS
from robot import Robot
from common import pose_from_rot,features as oldfeatures,lengths,metrics,dump,sha
from train import load_net,predict as oldpredict
sys.path.insert(0,str(ROOT/'experiments/multi_robot_condition_training_20261030'))
from train_compare import restore
from pilot import features as newfeatures,detailed

OUT=ROOT/'work/multi_robot_ik_revalidation_matched_20261030';RESULT=Path(__file__).parent/'results'
PREV=ROOT/'work/cross_robot_custom_20261030';NEW=ROOT/'work/multi_robot_condition_training_20261030'
OLD=ROOT/'work/unseen_morphology_baselines_20261028/ours_retrain/models'
DET=ROOT/'work/unseen_morphology_deterministic_20261029'
HANDS=['linker','inspire','ability','svh'];SEEDS=[7,17,27]
ROUTES=[f'{mode}_{seed}' for mode in ['legacy','length','geometry'] for seed in SEEDS]+['reference']

def setup(hand,d):
    if hand=='linker':
        m=Robot();m.n=len(m.joints);rest=d['target_rest'][d['target_group']=='custom'][0];C=d['human_to_robot']
        audit={'backend':'original Robot/FastPredictor','effective_dof':len(m.active),'active':m.active,'A':m.A.tolist(),'b':m.b.tolist(),'locked':{},'urdf':str(ROOT/'left/linkerhand_l20_left.urdf')}
    else:
        cfg=json.loads((PREV/hand/'protocol.json').read_text());g=dict(np.load(PREV/hand/'geometry.npz'))
        assert sha(PATHS[hand])==cfg['urdf_sha256'] and sha(PREV/hand/'geometry.npz')==cfg['geometry_sha256']
        m=Model(PATHS[hand]);m.set_sites(sites_for(hand,m,g['virtual_marker_ratios'],cfg['virtual_markers_authorized']))
        rest=g['custom_rest_m'];C=g['human_to_robot'];audit=m.audit();audit['validation']=m.validate()
    assert np.max(abs(C.T@C-np.eye(3)))<1e-10
    return m,rest,C,audit

def prior_arrays(hand,route,ids):
    if hand=='linker':
        name='reference_custom' if route=='reference' else 'ours_seed'+route.split('_')[1]
        path=DET/'robot_outputs'/f'{name}.npz';z=np.load(path)
        order={v:i for i,v in enumerate(z['source_id'])};idx=np.array([order[x] for x in ids])
        return path,{'prediction':z['points16'][idx],'target':z['backend_input16'][idx],'reference':z['reference16'][idx],'success':~z['failed'][idx],'q':z['full_q'][idx]}
    name='reference' if route=='reference' else route.split('_')[1]
    path=PREV/hand/f'robot_{name}.npz';z=np.load(path)
    assert np.array_equal(z['source_ids'],ids)
    return path,{'prediction':z['prediction_robot_m'],'target':z['target_robot_m'],'reference':z['reference_robot_m'],'success':z['success'],'q':z['q_full']}

def freeze(d):
    if (OUT/'protocol.json').exists():raise RuntimeError('Existing run; refusing overwrite')
    OUT.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    si=np.flatnonzero(d['usage']=='test_unseen');assert len(si)==4053 and set(d['subject'][si])=={10,11,24,25,26}
    assert json.loads((NEW/'status.json').read_text())['stage']=='complete'
    weights={};nets={};init={}
    for mode in ['legacy','length','geometry']:
        for seed in SEEDS:
            key=f'{mode}_{seed}';path=OLD/f'D_seed{seed}.npz' if mode=='legacy' else NEW/f'seed{seed}/{mode}_best.npz'
            t=time.perf_counter();nets[key]=load_net(path) if mode=='legacy' else restore(path,mode);init[key]=(time.perf_counter()-t)*1000
            weights[key]={'path':str(path),'sha256':sha(path)}
    config={}
    for hand in HANDS:
        out=OUT/hand;out.mkdir();t=time.perf_counter();m,rest,C,audit=setup(hand,d);initial=(time.perf_counter()-t)*1000
        ref=pose_from_rot(d['world_rotations'][si],rest)@C.T
        historical={}
        for route in [f'legacy_{s}' for s in SEEDS]+['reference']:
            path,z=prior_arrays(hand,route,d['ids'][si]);assert np.max(abs(ref-z['reference']))<1e-10
            historical[route]={'path':str(path),'sha256':sha(path)}
        np.savez_compressed(out/'geometry.npz',custom_rest_m=rest,human_to_robot=C,source_indices=si,source_ids=d['ids'][si],reference_robot_m=ref)
        dump(out/'model_audit.json',audit)
        config[hand]={'geometry_sha256':sha(out/'geometry.npz'),'model_audit_sha256':sha(out/'model_audit.json'),
          'urdf_sha256':sha(Path(audit['urdf'])),'historical':historical,'model_setup_and_validation_ms':initial}
    cpufile=Path('/proc/cpuinfo');cpu=[x.split(':',1)[1].strip() for x in cpufile.read_text().splitlines() if x.startswith('model name')][0]
    deps=[Path(__file__),ROOT/'experiments/cross_robot_custom_20261030/urdf_model.py',ROOT/'experiments/cross_robot_custom_20261030/prepare.py',ROOT/'experiments/shared_motion_expansion/robot.py',ROOT/'experiments/shared_motion_expansion/fast_urdf_predictor.py',ROOT/'experiments/shared_motion_expansion/common.py',ROOT/'experiments/shared_motion_expansion/train.py',ROOT/'scripts/train_shared_human_motion.py',ROOT/'experiments/geometry_condition_pilot_20261030/pilot.py',ROOT/'experiments/multi_robot_condition_training_20261030/train_compare.py']
    p={'hands':HANDS,'routes':ROUTES,'frames_per_hand_route':len(si),'seeds':SEEDS,'weights':weights,'hands_config':config,
       'data_sha256':sha(ROOT/'work/expansion/data.npz'),'new_training_protocol_sha256':sha(NEW/'protocol.json'),
       'code_sha256':{str(f.relative_to(ROOT)):sha(f) for f in deps},
       'solver':'unchanged hybrid position+bone vectors TRF, max_nfev40, ftol/xtol1e-7 gtol1e-8; independent-frame 1%interior zero init; original full limits/mimic',
       'warmup':20,'interleaving':'all10routes cyclic shift by frame; initialized once, no prior-state dependence',
       'timing':'perf_counter single frame; preprocessing+decode+rigid transform+IK; exclude capture, source estimation/canonicalization, weight/model initialization, teacher and serialization; reference route IK only',
       'environment':{'cpu':cpu,'platform':platform.platform(),'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'cpu_affinity':sorted(os.sched_getaffinity(0)),'threads':{k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED']},'exclusive_cpu':False},
       'worker_executables':{h:os.environ.get('LINKER_PYTHON', sys.executable) if h=='linker' else sys.executable for h in HANDS},
       'runtime_match':'LinkerHand retains historical dex_env NumPy/SciPy and frozen observations21 first16; other hands retain their system Python runtime and expansion source. All routes within a hand share identical inputs/runtime. Cross-hand latency is not a single-library controlled comparison.',
       'linker_observations_sha256':sha(DET/'observations21.npz'),
       'failed_attempt_preserved':str(ROOT/'work/multi_robot_ik_revalidation_20261030'),
       'weight_loading_ms':init,'legacy_and_reference_replay_tolerance_m':1e-6,'network_replay_tolerance_m':1e-6,
       'scope':'frozen weights only; no training or parameter changes; legacy history rerun retained; known robot targets/unseen humans; no physical timestamps or grasp metrics'}
    dump(OUT/'protocol.json',p);dump(RESULT/'protocol.json',p)
    return p,nets,si

def run(hand,d,p,nets,si):
    out=OUT/hand;m,rest,C,audit=setup(hand,d);N=len(si)
    source=np.load(DET/'observations21.npz')['points21_m'][si,:16] if hand=='linker' else d['source'][si]
    assert np.max(abs(source-d['source'][si]))<1e-12
    ref=pose_from_rot(d['world_rotations'][si],rest);refrobot=ref@C.T
    rests=np.broadcast_to(rest,(N,16,3));rest1=rest[None];L=lengths(rest)[None];pred={};human={};single={};maxdiff=0.
    for route in ROUTES[:-1]:
        mode=route.split('_')[0]
        pred[route]=oldpredict(*nets[route],oldfeatures(source,np.broadcast_to(L,(N,15)))) if mode=='legacy' else (nets[route].predict(newfeatures(source,rests,mode))*.1).reshape(-1,16,3)
        human[route]=detailed(pred[route],ref,d['subject'][si])
        if mode!='legacy':
            seed=route.split('_')[1];saved=np.load(NEW/f'seed{seed}/test_outputs.npz');mask=saved['target_indices']==p_target(hand)
            assert np.array_equal(saved['source_ids'][mask],d['ids'][si])
            assert np.max(abs(pred[route]-saved[mode+'_m'][mask]))<1e-12
    old={route:prior_arrays(hand,route,d['ids'][si])[1] for route in [f'legacy_{s}' for s in SEEDS]+['reference']}
    np.savez_compressed(out/'human_outputs.npz',source_indices=si,source_ids=d['ids'][si],subject=d['subject'][si],sequence=d['sequence'][si],frame=d['frame'][si],source_m=source,reference_m=ref,**{k+'_m':v for k,v in pred.items()})
    dump(out/'human_metrics.json',human)
    points={};qs={};us={};times={};states={}
    for route in ROUTES:
        points[route]=np.zeros((N,16,3));qs[route]=np.zeros((N,m.n));us[route]=np.zeros((N,len(m.active)));times[route]=np.zeros((N,5));states[route]=[]
        for k in range(20):m.solve((ref[k] if route=='reference' else pred[route][k])@C.T)
    for i in range(N):
        order=ROUTES[i%len(ROUTES):]+ROUTES[:i%len(ROUTES)]
        for route in order:
            t0=time.perf_counter()
            if route=='reference':target=refrobot[i];t1=t2=t3=t0
            else:
                mode=route.split('_')[0]
                x=oldfeatures(source[i:i+1],L) if mode=='legacy' else newfeatures(source[i:i+1],rest1,mode);t1=time.perf_counter()
                native=oldpredict(*nets[route],x)[0] if mode=='legacy' else (nets[route].predict(x)*.1).reshape(16,3);t2=time.perf_counter()
                target=native@C.T;t3=time.perf_counter()
            u,q,pts,st=m.solve(target);t4=time.perf_counter()
            if route!='reference':maxdiff=max(maxdiff,float(np.max(abs(native-pred[route][i]))))
            points[route][i]=pts;qs[route][i]=q;us[route][i]=u;states[route].append(st);times[route][i]=[t1-t0,t2-t1,t3-t2,t4-t3,t4-t0]
        if (i+1)%250==0 or i+1==N:
            dump(OUT/'status.json',{'stage':'IK','hand':hand,'completed_frames':i+1,'total':N});print(hand,i+1,'/',N,flush=True)
    assert maxdiff<p['network_replay_tolerance_m']
    replay={};result={}
    for route in ROUTES:
        target=refrobot if route=='reference' else pred[route]@C.T;st=states[route];tm=times[route]*1000
        r={'human':None if route=='reference' else human[route], 'tracking':detailed(points[route],target,d['subject'][si]),'end_to_end':detailed(points[route],refrobot,d['subject'][si]),
          'nonconverged':sum(not a['success'] for a in st),'fallback':sum(a['fallback'] for a in st),'limit_active_frames':sum(a['limit_active'] for a in st),
          'max_limit_violation_rad':max(a['full_limit_violation_rad'] for a in st),'max_coupling_residual_rad':float(np.max(abs(qs[route]-(us[route]@m.A.T+m.b)))),
          'latency_ms':{k:{'mean':float(v.mean()),'p95':float(np.quantile(v,.95)),'max':float(v.max())} for k,v in zip(['preprocess','decode','transform','ik','total'],tm.T)},
          'over_60hz':int((tm[:,4]>1000/60).sum()),'over_100hz':int((tm[:,4]>10).sum())}
        assert r['max_limit_violation_rad']<1e-10 and r['max_coupling_residual_rad']<1e-12
        fields={'source_indices':si,'source_ids':d['ids'][si],'subject':d['subject'][si],'sequence':d['sequence'][si],'frame':d['frame'][si],
          'target_robot_m':target,'reference_robot_m':refrobot,'prediction_robot_m':points[route],'u':us[route],'q_full':qs[route],'seconds':times[route]}
        for k in ['success','status','nfev','fallback','limit_active','full_limit_violation_rad','objective_norm_m']:fields[k]=np.array([a[k] for a in st])
        np.savez_compressed(out/f'{route}.npz',**fields)
        if route in old:
            o=old[route];replay[route]={'point_max_abs_m':float(np.max(abs(points[route]-o['prediction']))),'input_max_abs_m':float(np.max(abs(target-o['target']))),'q_max_abs_rad':float(np.max(abs(qs[route]-o['q']))),'success_mismatches':int(np.count_nonzero(fields['success']!=o['success']))}
            assert replay[route]['point_max_abs_m']<p['legacy_and_reference_replay_tolerance_m']
            assert replay[route]['input_max_abs_m']<p['network_replay_tolerance_m']
        result[route]=r
    dump(out/'metrics.json',result);dump(RESULT/f'{hand}_metrics.json',result);dump(out/'replay.json',replay);dump(RESULT/f'{hand}_replay.json',replay)
    complete={'frames':N,'routes':ROUTES,'max_single_batch_m':maxdiff,'hashes':{f.name:sha(f) for f in out.glob('*.npz')}}
    dump(out/'complete.json',complete);print('COMPLETE',hand,{k:round(v['end_to_end']['coordinate_rmse_mm'],4) for k,v in result.items()},flush=True)

def p_target(hand):
    c=np.load(NEW/'common.npz');return int(np.unique(c['test_target_indices'][c['test_groups']==('old_custom' if hand=='linker' else hand)])[0])

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--worker',choices=HANDS);args=ap.parse_args()
    d=dict(np.load(ROOT/'work/expansion/data.npz'))
    if args.worker:
        p=json.loads((OUT/'protocol.json').read_text());assert sha(DET/'observations21.npz')==p['linker_observations_sha256']
        nets={};load_ms={}
        for route,info in p['weights'].items():
            path=Path(info['path']);assert sha(path)==info['sha256'];t=time.perf_counter()
            nets[route]=load_net(path) if route.startswith('legacy_') else restore(path,route.split('_')[0]);load_ms[route]=(time.perf_counter()-t)*1000
        env={'python_executable':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,'weight_loading_ms':load_ms,'pid':os.getpid(),'affinity':sorted(os.sched_getaffinity(0))}
        dump(OUT/args.worker/'worker_environment.json',env);dump(RESULT/f'{args.worker}_worker_environment.json',env)
        run(args.worker,d,p,nets,np.flatnonzero(d['usage']=='test_unseen'))
    else:
        p,nets,si=freeze(d)
        for hand in HANDS:
            subprocess.run([p['worker_executables'][hand],str(Path(__file__)),'--worker',hand],check=True,cwd=ROOT,env=os.environ)
        dump(OUT/'status.json',{'stage':'complete','hands':HANDS,'frames_per_route':len(si),'routes_per_hand':len(ROUTES)})
