"""Matched-data length vs rest-vector pilot: all robots and leave-one-robot-out."""
from pathlib import Path
import sys,json,time,os,platform
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/geometry_condition_pilot_20261030'))
from pilot import features,infer,direct,detailed,PARAMS
from common import MLP,pose_from_rot,metrics,dump,sha

OUT=ROOT/'work/multi_robot_condition_pilot_20261030'
RESULT=Path(__file__).parent/'results'
HANDS=['inspire','ability','svh'];SETTINGS=['all']+['leave_'+h for h in HANDS]
STEPS=5000;BATCH=256;SEED=7

def load():
    d=dict(np.load(ROOT/'work/expansion/data.npz'))
    robot=np.stack([np.load(ROOT/f'work/cross_robot_custom_20261030/{h}/geometry.npz')['custom_rest_m'] for h in HANDS])
    return d,np.concatenate([d['target_rest'],robot]),list(d['target_names'])+HANDS

def save_net(path,n):np.savez_compressed(path,**{k:getattr(n,k) for k in PARAMS})
def restore(path,mode):
    n=MLP(60 if mode=='length' else 90,128,48,SEED);z=np.load(path)
    for k in PARAMS:setattr(n,k,z[k])
    return n

def freeze(d,rest,names):
    if (OUT/'protocol.json').exists():raise RuntimeError('Existing frozen run; refuse overwrite')
    OUT.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    tr=np.flatnonzero(d['usage']=='train');va=np.flatnonzero(d['usage']=='validation');te=np.flatnonzero(d['usage']=='test_unseen')
    assert (len(tr),len(va),len(te))==(12025,1796,4053)
    assert set(d['subject'][va])=={9} and set(d['subject'][te])=={10,11,24,25,26}
    subjects=np.unique(d['subject'][tr]);assert len(subjects)==21 and not set(subjects)&set(d['subject'][np.r_[va,te]])
    groups=[tr[d['subject'][tr]==s] for s in subjects];rng=np.random.default_rng(SEED)
    source=[];nmax=max(map(len,groups))
    while sum(len(x) for x in source)<STEPS*BATCH:
        rows=np.stack([np.resize(rng.permutation(g),nmax) for g in groups],axis=1)
        source.append(rows[:,rng.permutation(len(groups))].reshape(-1))
    si=np.concatenate(source)[:STEPS*BATCH].astype(np.int32)
    assert set(si)==set(tr)
    real=np.flatnonzero(d['target_group']=='train');aug=np.flatnonzero(d['target_group']=='aug_train');old=int(np.flatnonzero(d['target_group']=='custom')[0])
    test_si=[];test_ti=[];labels=[]
    for ti in np.flatnonzero(d['target_group']=='test'):
        subject=int(names[ti].rsplit('_',1)[1]);sel=te[d['subject'][te]!=subject]
        test_si.extend(sel);test_ti.extend([ti]*len(sel));labels.extend(['human']*len(sel))
    assert len(test_si)==16212
    for ti,label in [(old,'old_custom')]+[(len(d['target_rest'])+i,h) for i,h in enumerate(HANDS)]:
        test_si.extend(te);test_ti.extend([ti]*len(te));labels.extend([label]*len(te))
    np.savez_compressed(OUT/'common.npz',train_source_indices=si,validation_source_indices=va,test_source_indices=np.array(test_si),test_target_indices=np.array(test_ti),test_groups=np.array(labels),target_rest_m=rest,target_names=np.array(names))
    settings={}
    for setting in SETTINGS:
        path=OUT/setting;path.mkdir()
        included=[h for h in HANDS if setting!='leave_'+h];robotids=[names.index(h) for h in included]
        rng=np.random.default_rng(117);ti=np.empty((STEPS,BATCH),np.int16)
        for step in range(STEPS):
            arr=np.concatenate([rng.choice(real,64),rng.choice(aug,64),np.full(64,old),rng.choice(robotids,64)])
            ti[step]=arr[rng.permutation(BATCH)]
        assert not set(np.unique(ti)) & set(np.flatnonzero(np.isin(d['target_group'],['test','aug_test','val'])))
        if setting!='all':assert names.index(setting[6:]) not in ti
        np.savez_compressed(path/'pairs.npz',target_indices=ti.reshape(-1))
        settings[setting]={'training_robots':included,'validation_robots':included,'pairs_sha256':sha(path/'pairs.npz'),
          'validation_targets':{'human':int(np.flatnonzero(d['target_group']=='val')[0]),'old_custom':old,**{h:names.index(h) for h in included}}}
    protocol={'seed':SEED,'steps':STEPS,'batch_size':BATCH,'presentations_per_model':STEPS*BATCH,
       'input':'source 45 unit bone directions; target 15 lengths or 45 rest bone components',
       'network':'two 128 tanh hidden layers, 48 direct coordinate outputs; 30512 vs 34352 parameters',
       'scaling':'same fixed physical scales: target /0.05 m, output /0.1 m; source unit directions',
       'optimizer':'existing MLP Adam, weight_decay1e-5, lr1e-3 first3500 then3e-4; from scratch',
       'source_sampling':'balanced round-robin subjects, exhausting every frame within each cycle, all12025covered',
       'target_sampling':'per256:64realHuman,64existingAugHuman,64oldCustom,64uniformIncludedRobots; identical pairs for both modes',
       'validation':'subject9 all1796; every250updates select minimum sqrt(0.5*humanMSE+0.25*oldCustomMSE+0.25*meanIncludedRobotMSE); no left-out robot',
       'test':'all4053unseen sources to each custom; all16212 distinct-subject human pairs; no test-driven selection',
       'human_targets_excluded_from_training':['test','aug_test','val'],'settings':settings,
       'data_sha256':sha(ROOT/'work/expansion/data.npz'),'common_sha256':sha(OUT/'common.npz'),
       'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'experiments/geometry_condition_pilot_20261030/pilot.py',ROOT/'experiments/shared_motion_expansion/common.py',ROOT/'scripts/train_shared_human_motion.py']},
       'geometry_sha256':{h:sha(ROOT/f'work/cross_robot_custom_20261030/{h}/geometry.npz') for h in HANDS},
       'python':platform.python_version(),'numpy':np.__version__,
       'threads':{k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED']},
       'scope':'one-seed short-run human decoder comparison; no IK, no realtime claim; no legacy modifications'}
    dump(OUT/'protocol.json',protocol);dump(RESULT/'protocol.json',protocol)
    return protocol

def train(setting,d,rest,p,c):
    out=OUT/setting;si=c['train_source_indices'];ti=np.load(out/'pairs.npz')['target_indices'];va=c['validation_source_indices']
    cfg=p['settings'][setting];vs={};vx={m:{} for m in ['length','geometry']}
    for label,t in cfg['validation_targets'].items():
        target=np.broadcast_to(rest[t],(len(va),16,3));vs[label]=pose_from_rot(d['world_rotations'][va],target)
        for m in vx:vx[m][label]=features(d['source'][va],target,m)
    nets={m:MLP(60 if m=='length' else 90,128,48,SEED) for m in vx};states={m:{'step':0} for m in vx}
    best={m:float('inf') for m in vx};beststep={};history=[];times={m:0. for m in vx};begin=time.perf_counter()
    for step in range(STEPS):
        sl=slice(step*BATCH,(step+1)*BATCH);source=d['source'][si[sl]];target=rest[ti[sl]]
        y=pose_from_rot(d['world_rotations'][si[sl]],target).reshape(-1,48)/.1
        for m,n in nets.items():
            x=features(source,target,m);t=time.perf_counter();n.step(x,y,states[m],lr=1e-3 if step<3500 else 3e-4);times[m]+=time.perf_counter()-t
        if (step+1)%250==0:
            row={'step':step+1}
            for m,n in nets.items():
                scores={label:float(np.mean(((n.predict(x).reshape(-1,16,3)*.1-vs[label])*1000)**2)) for label,x in vx[m].items()}
                value=float(np.sqrt(.5*scores['human']+.25*scores['old_custom']+.25*np.mean([scores[h] for h in cfg['training_robots']])))
                row[m]={'weighted_rmse_mm':value,'target_rmse_mm':{k:float(np.sqrt(v)) for k,v in scores.items()}}
                if value<best[m]:best[m]=value;beststep[m]=step+1;save_net(out/f'{m}_best.npz',n)
            history.append(row);dump(out/'history.json',history)
            dump(OUT/'status.json',{'stage':'training','setting':setting,'step':step+1,'total':STEPS})
            print(setting,step+1,{m:round(row[m]['weighted_rmse_mm'],4) for m in nets},flush=True)
    meta={'updates':{m:s['step'] for m,s in states.items()},'best_step':beststep,'best_validation_rmse_mm':best,
       'optimization_seconds':times,'total_training_validation_seconds':time.perf_counter()-begin,
       'parameters':{m:sum(getattr(n,k).size for k in PARAMS) for m,n in nets.items()}}
    dump(out/'training.json',meta);dump(RESULT/f'{setting}_training.json',meta);dump(RESULT/f'{setting}_history.json',history)

def evaluate(setting,d,rest,c):
    out=OUT/setting;si=c['test_source_indices'];ti=c['test_target_indices'];labels=c['test_groups']
    source=d['source'][si];target=rest[ti];ref=pose_from_rot(d['world_rotations'][si],target)
    pred={m:infer(restore(out/f'{m}_best.npz',m),source,target,m) for m in ['length','geometry']}
    pred['direction_control']=direct(source,target);pred['palm_geometry_control']=direct(source,target,True)
    result={}
    for label in ['human','old_custom']+HANDS:
        mask=labels==label;result[label]={}
        for method,x in pred.items():
            assert np.isfinite(x).all();r=detailed(x[mask],ref[mask],d['subject'][si[mask]])
            r['by_target']={str(c['target_names'][t]):metrics(x[mask&(ti==t)],ref[mask&(ti==t)]) for t in np.unique(ti[mask])}
            r['macro_target_rmse_mm']=float(np.mean([a['coordinate_rmse_mm'] for a in r['by_target'].values()]))
            result[label][method]=r
    np.savez_compressed(out/'test_outputs.npz',source_indices=si,target_indices=ti,source_ids=d['ids'][si],subject=d['subject'][si],sequence=d['sequence'][si],frame=d['frame'][si],reference_m=ref,**{m+'_m':x for m,x in pred.items()})
    dump(out/'metrics.json',result);dump(RESULT/f'{setting}_metrics.json',result)
    dump(out/'complete.json',{'test_pairs':len(si),'hashes':{f.name:sha(f) for f in out.glob('*.npz')}})
    print('COMPLETE',setting,{k:{m:round(v['coordinate_rmse_mm'],4) for m,v in r.items()} for k,r in result.items()},flush=True)

if __name__=='__main__':
    d,rest,names=load();p=freeze(d,rest,names);c=dict(np.load(OUT/'common.npz'))
    for setting in SETTINGS:train(setting,d,rest,p,c);evaluate(setting,d,rest,c)
    dump(OUT/'status.json',{'stage':'complete','settings':SETTINGS,'models':8})
