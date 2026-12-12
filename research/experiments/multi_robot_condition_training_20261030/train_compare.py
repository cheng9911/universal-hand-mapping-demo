"""Three-seed training: full geometry primary, length descriptor comparator."""
from pathlib import Path
import sys,json,time,os,platform
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/geometry_condition_pilot_20261030'))
from pilot import features,infer,direct,detailed,PARAMS
from common import MLP,pose_from_rot,metrics,dump,sha
OUT=ROOT/'work/multi_robot_condition_training_20261030'
RESULT=Path(__file__).parent/'results'
SEEDS=[7,17,27];STEPS=30000;BATCH=256;HANDS=['inspire','ability','svh']

def restore(path,mode):
    n=MLP(60 if mode=='length' else 90,128,48);z=np.load(path)
    for k in PARAMS:setattr(n,k,z[k])
    return n

def freeze(d):
    if (OUT/'protocol.json').exists():raise RuntimeError('Existing run; refusing overwrite')
    OUT.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    prior=ROOT/'work/multi_robot_condition_pilot_20261030/common.npz';c=dict(np.load(prior))
    # Reuse exactly the already frozen test pairs, geometry and validation source set.
    del c['train_source_indices']
    np.savez_compressed(OUT/'common.npz',**c)
    tr=np.flatnonzero(d['usage']=='train');va=c['validation_source_indices'];te=c['test_source_indices']
    assert len(tr)==12025 and len(va)==1796 and len(te)==32424
    assert np.all(d['usage'][va]=='validation') and np.all(d['usage'][te]=='test_unseen')
    subjects=np.unique(d['subject'][tr]);groups=[tr[d['subject'][tr]==s] for s in subjects]
    assert len(subjects)==21 and not set(subjects)&set(d['subject'][np.r_[va,te]])
    real=np.flatnonzero(d['target_group']=='train');aug=np.flatnonzero(d['target_group']=='aug_train')
    old=int(np.flatnonzero(d['target_group']=='custom')[0]);robotids=np.array([list(c['target_names']).index(h) for h in HANDS])
    pairs={}
    for seed in SEEDS:
        out=OUT/f'seed{seed}';out.mkdir();rng=np.random.default_rng(seed);streams=[];nmax=max(map(len,groups))
        while sum(map(len,streams))<STEPS*BATCH:
            rows=np.stack([np.resize(rng.permutation(g),nmax) for g in groups],axis=1)
            streams.append(rows[:,rng.permutation(len(groups))].reshape(-1))
        si=np.concatenate(streams)[:STEPS*BATCH].astype(np.int32);assert set(si)==set(tr)
        rng=np.random.default_rng(seed+110);ti=np.empty((STEPS,BATCH),np.int16)
        for step in range(STEPS):
            a=np.r_[rng.choice(real,64),rng.choice(aug,64),np.full(64,old),rng.choice(robotids,64)]
            ti[step]=a[rng.permutation(BATCH)]
        np.savez_compressed(out/'pairs.npz',source_indices=si,target_indices=ti.reshape(-1))
        pairs[str(seed)]=sha(out/'pairs.npz')
    deps=[Path(__file__),ROOT/'experiments/geometry_condition_pilot_20261030/pilot.py',ROOT/'experiments/shared_motion_expansion/common.py',ROOT/'scripts/train_shared_human_motion.py']
    p={'primary':'geometry','comparator':'length','seeds':SEEDS,'updates_per_model':STEPS,'batch_size':BATCH,
       'presentations_per_model':STEPS*BATCH,'architecture':'45 source directions + 15 lengths OR 45 rest bone components; 128 tanh,128 tanh,48 coordinates',
       'scaling':'target /0.05m; output /0.1m; unit source directions; same as matched pilot',
       'training':'fresh independent models; original NumPy Adam MSE weight_decay1e-5; cosine lr 1e-3 to 1e-4 over30000 steps; no early stopping',
       'source_sampling':'subject round-robin; each subject frames exhausted each cycle; all12025covered',
       'target_sampling':'each batch:64train human,64original aug_train human,64old Custom,64uniform three robots; identical pairs for both descriptors',
       'validation':'subject9 all1796; every1000steps; choose min sqrt(0.5humanMSE+0.25oldCustomMSE+0.25meanRobotMSE)',
       'validation_targets':{'human':int(np.flatnonzero(d['target_group']=='val')[0]),'old_custom':old,**dict(zip(HANDS,map(int,robotids)))},
       'test':'same 32424 pairs as matched pilot; 16212 distinct-subject human pairs + 4053 each old Custom/Inspire/Ability/SVH; only after all training',
       'robot_targets':'URDF-derived human-topology Custom skeletons, not native MANO meshes; prior approved markers preserved',
       'scope':'all three robot targets known in training; unseen source humans; no claim of unseen robot transfer or robot IK',
       'source_code_sha256':{str(x.relative_to(ROOT)):sha(x) for x in deps},
       'data_sha256':sha(ROOT/'work/expansion/data.npz'),'prior_common_sha256':sha(prior),'common_sha256':sha(OUT/'common.npz'),'pairs_sha256':pairs,
       'python':platform.python_version(),'numpy':np.__version__,'threads':{k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED']}}
    dump(OUT/'protocol.json',p);dump(RESULT/'protocol.json',p)
    return c,p

def train(seed,d,c,p):
    out=OUT/f'seed{seed}';pairs=np.load(out/'pairs.npz');si=pairs['source_indices'];ti=pairs['target_indices'];rest=c['target_rest_m'];va=c['validation_source_indices']
    vx={m:{} for m in ['length','geometry']};vref={}
    for label,t in p['validation_targets'].items():
        target=np.broadcast_to(rest[t],(len(va),16,3));vref[label]=pose_from_rot(d['world_rotations'][va],target)
        for m in vx:vx[m][label]=features(d['source'][va],target,m)
    nets={m:MLP(60 if m=='length' else 90,128,48,seed) for m in vx};state={m:{'step':0} for m in vx}
    best={m:float('inf') for m in vx};beststep={};history=[];times={m:0. for m in vx};begin=time.perf_counter()
    for step in range(STEPS):
        sl=slice(step*BATCH,(step+1)*BATCH);source=d['source'][si[sl]];target=rest[ti[sl]]
        y=pose_from_rot(d['world_rotations'][si[sl]],target).reshape(-1,48)/.1
        lr=1e-4+.5*9e-4*(1+np.cos(np.pi*step/(STEPS-1)))
        for m,n in nets.items():
            x=features(source,target,m);t=time.perf_counter();n.step(x,y,state[m],lr=lr);times[m]+=time.perf_counter()-t
        if (step+1)%1000==0:
            row={'step':step+1,'lr':float(lr)}
            for m,n in nets.items():
                scores={label:float(np.mean(((n.predict(x).reshape(-1,16,3)*.1-vref[label])*1000)**2)) for label,x in vx[m].items()}
                value=float(np.sqrt(.5*scores['human']+.25*scores['old_custom']+.25*np.mean([scores[h] for h in HANDS])))
                row[m]={'weighted_rmse_mm':value,'target_rmse_mm':{k:float(np.sqrt(v)) for k,v in scores.items()}}
                if value<best[m]:
                    best[m]=value;beststep[m]=step+1
                    np.savez_compressed(out/f'{m}_best.npz',**{k:getattr(n,k) for k in PARAMS})
            history.append(row);dump(out/'history.json',history)
            dump(OUT/'status.json',{'stage':'training','seed':seed,'step':step+1,'total':STEPS})
            print(seed,step+1,{m:round(row[m]['weighted_rmse_mm'],5) for m in nets},flush=True)
    meta={'updates':{m:s['step'] for m,s in state.items()},'best_step':beststep,'best_validation_rmse_mm':best,
       'optimization_seconds':times,'total_training_validation_seconds':time.perf_counter()-begin,
       'parameters':{m:sum(getattr(n,k).size for k in PARAMS) for m,n in nets.items()}}
    dump(out/'training.json',meta);dump(RESULT/f'seed{seed}_training.json',meta);dump(RESULT/f'seed{seed}_history.json',history)

def evaluate(seed,d,c):
    out=OUT/f'seed{seed}';si=c['test_source_indices'];ti=c['test_target_indices'];labels=c['test_groups'];target=c['target_rest_m'][ti]
    source=d['source'][si];ref=pose_from_rot(d['world_rotations'][si],target)
    pred={m:infer(restore(out/f'{m}_best.npz',m),source,target,m) for m in ['length','geometry']}
    result={}
    for label in ['human','old_custom']+HANDS:
        mask=labels==label;result[label]={}
        for m,x in pred.items():
            assert np.isfinite(x).all();r=detailed(x[mask],ref[mask],d['subject'][si[mask]])
            r['by_target']={str(c['target_names'][t]):metrics(x[mask&(ti==t)],ref[mask&(ti==t)]) for t in np.unique(ti[mask])}
            r['macro_target_rmse_mm']=float(np.mean([v['coordinate_rmse_mm'] for v in r['by_target'].values()]))
            result[label][m]=r
    np.savez_compressed(out/'test_outputs.npz',source_indices=si,target_indices=ti,source_ids=d['ids'][si],subject=d['subject'][si],sequence=d['sequence'][si],frame=d['frame'][si],reference_m=ref,**{m+'_m':x for m,x in pred.items()})
    dump(out/'metrics.json',result);dump(RESULT/f'seed{seed}_metrics.json',result)
    dump(out/'complete.json',{'pairs':len(si),'hashes':{f.name:sha(f) for f in out.glob('*.npz')}})
    print('TEST',seed,{k:{m:round(v['coordinate_rmse_mm'],4) for m,v in r.items()} for k,r in result.items()},flush=True)

if __name__=='__main__':
    d=dict(np.load(ROOT/'work/expansion/data.npz'));c,p=freeze(d)
    for seed in SEEDS:train(seed,d,c,p)
    for seed in SEEDS:evaluate(seed,d,c)
    dump(OUT/'status.json',{'stage':'complete','models':6,'seeds':SEEDS})
