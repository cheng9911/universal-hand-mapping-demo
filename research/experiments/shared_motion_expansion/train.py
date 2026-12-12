"""Controlled A--E training with exhaustive source coverage, no test selection."""
from common import *
import argparse,time,platform,os
PARAMS=['w1','b1','w2','b2','w3','b3']

def teacher(d,si,ti):return pose_from_rot(d['world_rotations'][si],d['target_rest'][ti])
def predict(net,norm,x):return ((net.predict((x-norm['xm'])/norm['xs'])*norm['ys']+norm['ym'])/1000).reshape(-1,16,3)
def load_net(path):
    z=np.load(path);n=MLP(z['w1'].shape[0],z['w1'].shape[1],48)
    for k in PARAMS:setattr(n,k,z[k])
    return n,{k:z[k] for k in ['xm','xs','ym','ys']}

class CoverageSampler:
    """Equal-subject cycles, without replacing a subject's frames until exhausted."""
    def __init__(self,indices,subject,rng,balanced):
        self.indices=indices;self.rng=rng;self.balanced=balanced
        self.groups=[indices[subject[indices]==s] for s in np.unique(subject[indices])] if balanced else [indices]
        self.queues=[rng.permutation(g) for g in self.groups];self.cursors=np.zeros(len(self.groups),int);self.next_group=0
    def take(self,n):
        out=[]
        for _ in range(n):
            g=self.next_group%len(self.groups);self.next_group+=1
            if self.cursors[g]==len(self.queues[g]):self.queues[g]=self.rng.permutation(self.groups[g]);self.cursors[g]=0
            out.append(self.queues[g][self.cursors[g]]);self.cursors[g]+=1
        return np.asarray(out)

def run(group,seed,steps,batch,hidden,smoke=False):
    if not smoke:
        cfg=json.loads((OUT/'protocol.json').read_text())
        assert steps==cfg['steps_per_run'] and batch==cfg['batch'] and [hidden,hidden]==cfg['hidden'] and seed in cfg['seeds']
        assert sha(OUT/'data.npz')==cfg['data_files_sha256']['data.npz']
    d=dict(np.load(OUT/'data.npz'));rng=np.random.default_rng(seed)
    trainidx=np.flatnonzero(d['small'] if group=='A' else d['split']=='train')
    targetidx=np.flatnonzero(d['target_group']=='train')
    if group=='A':targetidx=np.array([t for t in targetidx if int(d['target_names'][t].split('_')[-1]) in np.unique(d['subject'][trainidx])])
    custom=int(np.flatnonzero(d['target_group']=='custom')[0]);multi=group in ['D','E'];raw=group=='E'
    if multi:targetidx=np.r_[targetidx,np.flatnonzero(d['target_group']=='aug_train')]
    static=rng.choice(targetidx,len(d['ids']));static[rng.random(len(static))<.2]=custom
    prefix=OUT/('smoke' if smoke else 'models')/f'{group}_seed{seed}';prefix.parent.mkdir(exist_ok=True)
    if prefix.with_suffix('.json').exists() and not smoke:
        prior=json.loads(prefix.with_suffix('.json').read_text())
        assert prior['data_sha256']==sha(OUT/'data.npz') and prior['protocol_sha256']==sha(OUT/'protocol.json')
        assert prior['steps']==steps and prior['batch_size']==batch
        print('already complete',prefix,flush=True);return
    sampler=CoverageSampler(trainidx,d['subject'],rng,group in ['C','D','E'])
    # Normalization only from training sources and permitted training target morphologies.
    ni=np.tile(trainidx,4) if multi else trainidx
    nt=rng.choice(targetidx,len(ni)) if multi else static[ni]
    if multi:nt[np.arange(len(nt))%5==0]=custom
    nx=features(d['source'][ni],lengths(d['target_rest'][nt]),raw);ny=teacher(d,ni,nt).reshape(len(ni),48)*1000
    norm=dict(xm=nx.mean(0),xs=nx.std(0),ym=ny.mean(0),ys=ny.std(0))
    norm['xs'][norm['xs']<1e-8]=1;norm['ys'][norm['ys']<1e-8]=1
    net=MLP(nx.shape[1],hidden,48,seed);state={'step':0};best=float('inf');history=[]
    # Fixed validation shapes shared by all groups, including unseen validation morphology.
    vi=np.flatnonzero(d['split']=='val');vt=np.r_[np.flatnonzero(d['target_group']=='train')[[0,4,8]],np.flatnonzero(d['target_group']=='val'),custom]
    vsi=np.tile(vi,len(vt));vti=np.repeat(vt,len(vi))
    vx=features(d['source'][vsi],lengths(d['target_rest'][vti]),raw);vy=teacher(d,vsi,vti)
    exposure=np.zeros((len(d['ids']),len(d['target_names'])),np.int32)
    srcvisits=np.zeros(len(d['ids']),np.int32);offset=rng.integers(len(targetidx),size=len(d['ids']))
    t0=time.perf_counter();losses=[]
    for step in range(1,steps+1):
        si=sampler.take(batch)
        if multi:
            # Cycle target shapes per source, with every fifth visit reserved for Custom.
            ti=np.empty(len(si),int)
            for k,i in enumerate(si):
                v=srcvisits[i];ti[k]=custom if v%5==0 else targetidx[(offset[i]+v-v//5-1)%len(targetidx)];srcvisits[i]+=1
        else:ti=static[si]
        np.add.at(exposure,(si,ti),1)
        x=features(d['source'][si],lengths(d['target_rest'][ti]),raw);y=teacher(d,si,ti).reshape(batch,48)*1000
        lr=2e-4+1.8e-3*.5*(1+np.cos(np.pi*(step-1)/steps))
        loss=net.step((x-norm['xm'])/norm['xs'],(y-norm['ym'])/norm['ys'],state,lr=lr)
        if not np.isfinite(loss):raise ValueError(f'nonfinite loss {group} {seed} {step}')
        losses.append(loss)
        if step%500==0 or step==steps:
            p=predict(net,norm,vx);val=float(np.sqrt(np.mean(((p-vy)*1000)**2)))
            history.append(dict(step=step,validation_coordinate_rmse_mm=val,mean_train_normalized_mse=float(np.mean(losses)),elapsed_seconds=time.perf_counter()-t0));losses=[]
            if val<best:
                best=val;beststep=step;np.savez_compressed(prefix.with_suffix('.npz'),**{k:getattr(net,k) for k in PARAMS},**norm)
            print(group,seed,step,'val_mm',round(val,4),'seconds',round(time.perf_counter()-t0,1),flush=True)
    seen=exposure.sum(1)>0
    if not smoke:assert seen[trainidx].all(), 'not every training frame used'
    np.savez_compressed(prefix.parent/f'{prefix.name}_pairs.npz',exposure=exposure,source_ids=d['ids'],target_names=d['target_names'])
    report=dict(group=group,seed=seed,training_frames=len(trainidx),source_subjects=np.unique(d['subject'][trainidx]).tolist(),target_ids=targetidx.tolist()+[custom],raw_input=raw,steps=steps,batch_size=batch,examples_processed=steps*batch,parameters=sum(getattr(net,k).size for k in PARAMS),training_seconds=time.perf_counter()-t0,best_validation_coordinate_rmse_mm=best,selected_step=beststep,source_frames_used=int(seen.sum()),unique_pairs=int((exposure>0).sum()),min_targets_per_train_frame=int((exposure[trainidx]>0).sum(1).min()),max_targets_per_train_frame=int((exposure[trainidx]>0).sum(1).max()),history=history,data_sha256=sha(OUT/'data.npz'),protocol_sha256=sha(OUT/'protocol.json') if (OUT/'protocol.json').exists() else None,model_sha256=sha(prefix.with_suffix('.npz')),python=platform.python_version(),numpy=np.__version__,blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'))
    dump(prefix.with_suffix('.json'),report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--groups',default='ABCDE');p.add_argument('--seeds',default='7,17,27');p.add_argument('--steps',type=int,default=12000);p.add_argument('--batch',type=int,default=128);p.add_argument('--hidden',type=int,default=128);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    for g in a.groups:
        for s in map(int,a.seeds.split(',')):run(g,s,a.steps,a.batch,a.hidden,a.smoke)
