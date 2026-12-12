"""All frozen pairs with the official trained model, one online frame at a time."""
from s2h_online import *
import csv,argparse


def run(seed,collection):
    torch.set_num_threads(1);work=runtime.WORK;directory=work/'human_outputs'/collection;directory.mkdir(parents=True,exist_ok=True)
    name=f's2h_seed{seed}';path=directory/f'{name}.npz';done=directory/f'{name}_complete.json'
    if done.exists():
        assert sha(path)==json.loads(done.read_text())['output_sha256'];return
    net,checkpoint=load_completed(seed,custom=collection=='custom')
    obs=dict(np.load(work/'observations21.npz'));native=dict(np.load(work/'native_target_betas.npz'))
    betas=dict(zip(native['target_index'],native['beta']));data=ManoData()
    rows=list(csv.DictReader((work/f'{collection}_pairs.csv').open()))
    wi=int(np.flatnonzero(obs['usage']=='train')[0]);warm=S2HOnline(net,None if collection=='custom' else data.infer_shape(obs['points21_m'][wi]),data)
    for _ in range(16):warm(obs['points21_m'][wi])
    previous_target=None;previous_sequence=None;records=[];histories=[];source_history=[];start=time.perf_counter()
    for k,row in enumerate(rows):
        i=int(row['source_index']);ti=int(row['target_index'])
        assert row['source_id']==str(obs['source_id'][i])
        if ti!=previous_target:
            runner=S2HOnline(net,None if collection=='custom' else betas[ti],data);previous_target=ti
        key=(ti,row['source_subject'],row['sequence'])
        if key!=previous_sequence:runner.reset();source_history=[];previous_sequence=key
        result=runner(obs['points21_m'][i]);records.append(result)
        source_history=(source_history+[i])[-8:];histories.append([source_history[0]]*(8-len(source_history))+source_history)
        if k%500==0:print(name,collection,k,len(rows),'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    fields={k:np.array([r[k] for r in records]) for k in records[0]}
    fields['total_s']=fields['prep_s']+fields['map_s']+fields['post_s']
    fields['scaling']=np.ones(len(rows));fields['history_source_index']=np.array(histories)
    string_keys=['pair_id','source_id','sequence','target_id'];integer_keys=['source_index','source_subject','frame','target_index','target_subject']
    for key in string_keys:fields[key]=np.array([r[key] for r in rows])
    for key in integer_keys:fields[key]=np.array([int(r[key]) for r in rows])
    fields['input21']=obs['points21_m'][fields['source_index']]
    np.savez_compressed(path,**fields)
    dump(done,dict(method='Official Semantics2Hands ASRN with observation-input and frozen-data adapters',seed=seed,
        n=len(rows),collection=collection,checkpoint=checkpoint,output_sha256=sha(path),
        input_sha256=sha(work/'observations21.npz'),pair_sha256=sha(work/f'{collection}_pairs.csv'),
        training_protocol_sha256=sha(work/'s2h_training_freeze.json'),
        inference_code_sha256={p:sha(Path(__file__).parent/p) for p in ['s2h_online.py','run_s2h_comparison.py','s2h_custom.py']},
        temporal='Trailing8 observed sequence frames, repeat first observed frame for initial padding; current output only; no lookahead or physical-time claim',
        size_adaptation='Native normalized semantic coordinates plus target shape/TBS or skeleton offsets. No manual global scale; A/B identical, not duplicated.',
        timing='Single-frame observation fit + native ASM preprocessing, native forward and rotation conversion, common FK. Native semantic scoring excluded from timing as evaluation overhead.',
        wall_seconds=time.perf_counter()-start))
    print('Complete',name,collection,len(rows),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--collection',choices=['main','self_diagnostic','custom'],default='main');a=ap.parse_args();run(a.seed,a.collection)
