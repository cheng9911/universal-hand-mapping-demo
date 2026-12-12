"""Interleave all models on identical single-frame inputs to reduce order drift."""
from common import *
from train import load_net,predict
import time

def main():
    d=dict(np.load(OUT/'data.npz'));i=int(np.flatnonzero(d['usage']=='test_unseen')[0]);R=d['world_root_rotation'][i];w=d['world_wrist'][i];observed=d['source'][i:i+1]@R.T+w;l=lengths(d['target_rest'][d['target_group']=='custom'])
    paths=sorted(p for p in (OUT/'models').glob('*.npz') if not p.stem.endswith('_pairs'));nets=[load_net(p) for p in paths];costs=[[] for _ in paths];rng=np.random.default_rng(20261028)
    for rep in range(3200):
        for k in rng.permutation(len(paths)):
            net,norm=nets[k];t=time.perf_counter_ns();canonical=(observed-w)@R;x=features(canonical,l,paths[k].stem[0]=='E');t1=time.perf_counter_ns();predict(net,norm,x);t2=time.perf_counter_ns()
            if rep>=200:costs[k].append([(t1-t)/1e6,(t2-t1)/1e6,(t2-t)/1e6])
    result={}
    for k,path in enumerate(paths):
        a=np.array(costs[k]);t={name:dict(mean_ms=float(a[:,j].mean()),p95_ms=float(np.quantile(a[:,j],.95)),max_ms=float(a[:,j].max())) for j,name in enumerate(['calibration_and_features','network_decode','stage1_total'])}
        p=OUT/'evaluation'/f'{path.stem}.json';j=json.loads(p.read_text());j.setdefault('initial_sequential_timing',j['timing']);j['timing']=t;j['timing_protocol']='all15 models interleaved in seeded random order, identical source frame,200 warmup+3000 measured repetitions per model';dump(p,j);result[path.stem]=t
    dump(OUT/'interleaved_latency.json',result);print('measured15 models;45000 single-frame timed trials')
if __name__=='__main__':main()
