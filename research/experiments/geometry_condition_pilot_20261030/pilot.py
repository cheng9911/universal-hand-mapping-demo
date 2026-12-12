"""One-seed, paired-data pilot; no robot target or test pose used in training."""
from pathlib import Path
import sys, time, json, os
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/shared_motion_expansion'))
from common import P, MLP, dirs, lengths, reconstruct, pose_from_rot, metrics, dump, sha
from train import load_net, predict

OUT = ROOT/'work/geometry_condition_pilot_20261030'
RESULT = Path(__file__).parent/'results'
PARAMS = ['w1','b1','w2','b2','w3','b3']
PALM = np.array([0,3,6,9,12])
SEED, EPOCHS, BATCH = 7, 30, 256

def bones(rest):
    return rest[...,1:,:]-rest[...,P[1:],:]

def augment(n, rng, mean):
    # Engineering coverage, not samples claimed to be anatomically valid MANO.
    v = np.broadcast_to(dirs(mean), (n,15,3)).copy()
    rv = np.clip(rng.normal(0, np.deg2rad(20), (n,5,3)),
                 -np.deg2rad(40), np.deg2rad(40))
    rot = Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(n,5,3,3)
    v[:,PALM] = np.einsum('bfij,bfj->bfi',rot,v[:,PALM])
    l = lengths(mean)*rng.uniform(.5,2.,(n,15))
    return reconstruct(v,l)

def features(source, rest, mode):
    q = dirs(source).reshape(len(source),45)
    target = lengths(rest)/.05 if mode=='length' else bones(rest).reshape(len(source),45)/.05
    return np.concatenate([q,target],axis=1)

def infer(net, source, rest, mode):
    return (net.predict(features(source,rest,mode))*.1).reshape(-1,16,3)

def direct(source, rest, palm=False):
    q=dirs(source).copy()
    if palm:q[:,PALM]=dirs(rest)[:,PALM]
    return reconstruct(q,lengths(rest))

def detailed(pred, ref, subjects):
    r=metrics(pred,ref)
    r['by_subject']={str(s):metrics(pred[subjects==s],ref[subjects==s]) for s in np.unique(subjects)}
    r['macro_rmse_mm']=float(np.mean([v['coordinate_rmse_mm'] for v in r['by_subject'].values()]))
    return r

def main():
    OUT.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise RuntimeError('Existing run is immutable; do not restart over it')
    d=dict(np.load(ROOT/'work/expansion/data.npz'))
    tr=np.flatnonzero(d['usage']=='train');va=np.flatnonzero(d['usage']=='validation');te=np.flatnonzero(d['usage']=='test_unseen')
    assert len(tr)==12025 and len(va)==1796 and len(te)==4053
    assert set(d['subject'][te])=={10,11,24,25,26} and set(d['subject'][va])=={9}
    assert not set(d['subject'][tr]) & set(d['subject'][np.r_[va,te]])
    mean=d['target_rest'][d['target_group']=='train'].mean(0)
    subjects=np.unique(d['subject'][tr]);groups=[tr[d['subject'][tr]==s] for s in subjects]
    nmax=max(map(len,groups));n_epoch=nmax*len(groups)
    protocol=dict(seed=SEED,epochs=EPOCHS,batch_size=BATCH,hidden=128,
      modes={'length':'45 source directions + 15 target lengths','geometry':'45 source directions + 45 target rest bone vector components'},
      architecture='two tanh hidden layers; 48 coordinate outputs; original NumPy MLP Adam/MSE',
      scaling='unit source directions; target lengths/vectors /0.05 m; output coordinates /0.1 m',
      sampling='every train source used each epoch; each subject shuffled/cycled to max subject count; equal subject presentations',
      augmentation='train-mean directions; independent lengths Uniform(0.5,2)*train-mean lengths; five wrist-MCP vectors rotated with rotation-vector components clipped Normal(0,20deg) to +/-40deg; other rest directions fixed',
      synthetic_scope='engineering target geometry; not native MANO shape samples',
      training_frames=len(tr),validation_frames=len(va),test_frames=len(te),subjects=subjects.tolist(),
      presentations_per_epoch=n_epoch,updates_per_epoch=int(np.ceil(n_epoch/BATCH)),
      model_selection='minimum pooled coordinate MSE on fixed subject9 synthetic target pairs; test evaluated only after training',
      test_targets='three previously generated robot Custom geometries + old Custom; excluded from training and validation selection',
      source_input='canonical 16-point FK observation only; no source rotations/rest/beta online',
      teacher='source world rotations only for offline FK; same reference as prior experiment',
      fixed_controls=['source directions times target lengths','replace five palm directions by target rest directions then length reconstruction'],
      source_code_sha256=sha(Path(__file__)),data_sha256=sha(ROOT/'work/expansion/data.npz'),
      target_files={h:sha(ROOT/f'work/cross_robot_custom_20261030/{h}/geometry.npz') for h in ['inspire','ability','svh']},
      no_ik=True,no_existing_weights_modified=True,threads={k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED']})
    dump(OUT/'protocol.json',protocol);dump(RESULT/'protocol.json',protocol)
    rng=np.random.default_rng(SEED);vrng=np.random.default_rng(107)
    # Same source and lengths, independently varied palm layout: indistinguishable to length model.
    vrest1=augment(len(va),vrng,mean);vrest2=augment(len(va),vrng,mean)
    vrest2=reconstruct(dirs(vrest2),lengths(vrest1));vi=np.r_[va,va];vrest=np.concatenate([vrest1,vrest2])
    vref=pose_from_rot(d['world_rotations'][vi],vrest)
    collision_bound=float(np.sqrt(np.mean(((vref[:len(va)]-vref[len(va):])/2)**2))*1000)
    nets={m:MLP(60 if m=='length' else 90,128,48,SEED) for m in ['length','geometry']}
    state={m:{'step':0} for m in nets};best={m:float('inf') for m in nets};bestepoch={};history=[]
    timers={m:0. for m in nets};seen=np.zeros(len(d['source']),np.int64)
    start=time.perf_counter()
    for epoch in range(EPOCHS):
        # Oversample within each train subject only, while exhausting all frames first.
        si=np.concatenate([np.resize(rng.permutation(g),nmax) for g in groups]);rng.shuffle(si)
        np.add.at(seen,si,1);rest=augment(len(si),rng,mean);ref=pose_from_rot(d['world_rotations'][si],rest)
        xs={m:features(d['source'][si],rest,m) for m in nets};y=ref.reshape(-1,48)/.1
        lr=1e-3 if epoch<20 else 3e-4
        for k in range(0,len(si),BATCH):
            for m in nets:
                t=time.perf_counter();nets[m].step(xs[m][k:k+BATCH],y[k:k+BATCH],state[m],lr=lr);timers[m]+=time.perf_counter()-t
        row={'epoch':epoch+1,'lr':lr}
        for m,net in nets.items():
            val=metrics(infer(net,d['source'][vi],vrest,m),vref)['coordinate_rmse_mm'];row[m]=val
            if val<best[m]:
                best[m]=val;bestepoch[m]=epoch+1
                np.savez_compressed(OUT/f'{m}_best.npz',**{k:getattr(net,k) for k in PARAMS})
        history.append(row);dump(OUT/'history.json',history)
        print(json.dumps(row),flush=True)
    assert (seen[tr]>0).all() and not seen[np.r_[va,te]].any()
    for m,net in nets.items():
        z=np.load(OUT/f'{m}_best.npz')
        for k in PARAMS:setattr(net,k,z[k])
    validation={m:metrics(infer(net,d['source'][vi],vrest,m),vref) for m,net in nets.items()}
    result={'validation':validation,'length_input_collision_rmse_lower_bound_mm':collision_bound,
      'best_epoch':bestepoch,'train_seconds_by_model':timers,'wall_train_seconds':time.perf_counter()-start,
      'updates':{m:s['step'] for m,s in state.items()},'presentations_per_model':int(seen.sum()),
      'parameter_counts':{m:sum(getattr(n,k).size for k in PARAMS) for m,n in nets.items()},'test':{}}
    targets={h:np.load(ROOT/f'work/cross_robot_custom_20261030/{h}/geometry.npz')['custom_rest_m'] for h in ['inspire','ability','svh']}
    targets['old_custom']=d['target_rest'][d['target_group']=='custom'][0]
    oldnet,oldnorm=load_net(ROOT/'work/unseen_morphology_baselines_20261028/ours_retrain/models/D_seed7.npz')
    for name,skeleton in targets.items():
        rests=np.broadcast_to(skeleton,(len(te),16,3));source=d['source'][te];ref=pose_from_rot(d['world_rotations'][te],rests)
        predictions={m:infer(n,source,rests,m) for m,n in nets.items()}
        predictions['direction_control']=direct(source,rests)
        predictions['palm_geometry_control']=direct(source,rests,True)
        from common import features as oldfeatures
        predictions['old_frozen_seed7']=predict(oldnet,oldnorm,oldfeatures(source,lengths(rests)))
        assert all(np.isfinite(p).all() for p in predictions.values())
        result['test'][name]={m:detailed(p,ref,d['subject'][te]) for m,p in predictions.items()}
        np.savez_compressed(OUT/f'{name}_outputs.npz',source_ids=d['ids'][te],subject=d['subject'][te],sequence=d['sequence'][te],frame=d['frame'][te],source_m=source,target_rest_m=skeleton,reference_m=ref,**{m+'_m':p for m,p in predictions.items()})
    np.savez_compressed(OUT/'split_and_coverage.npz',train_indices=tr,validation_indices=va,test_indices=te,train_presentations=seen,validation_source_indices=vi,validation_target_rest_m=vrest,validation_reference_m=vref)
    result['hashes']={p.name:sha(p) for p in OUT.glob('*.npz')}
    dump(OUT/'results.json',result);dump(RESULT/'results.json',result);dump(RESULT/'history.json',history)
    dump(OUT/'status.json',{'stage':'complete','test_frames_per_target':len(te)})
    print('COMPLETE',json.dumps({k:{m:round(v['coordinate_rmse_mm'],4) for m,v in row.items()} for k,row in result['test'].items()}),flush=True)

if __name__=='__main__':main()
