"""Known Custom target, unseen human sources; independent of unseen-target main."""
from run_human_comparison import *
from custom_model import custom_model


def run_custom():
    import torch
    torch.set_num_threads(1);freeze();model=custom_model();directory=WORK/'human_outputs/custom';directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').exists():return
    cfg=dict(scope='Known Custom21 target, unseen source subjects',geometry_sha256=sha(WORK/'custom21_geometry.npz'),
        pair_sha256=sha(WORK/'custom_pairs.csv'),parent_protocol_sha256=sha(WORK/'vector_ours_protocol.json'),
        code_sha256=sha(Path(__file__)),settings='Same Vector A/B and ours settings as frozen main; target geometry extension explicitly user-approved')
    p=WORK/'custom_comparison_protocol.json'
    if p.exists():assert json.loads(p.read_text())==cfg
    else:dump(p,cfg)
    obs=dict(np.load(WORK/'observations21.npz'));data=ManoData()
    pairs=list(csv.DictReader((WORK/'custom_pairs.csv').open()))
    nets={f'ours_seed{s}':load_net(WORK/f'ours_retrain/models/D_seed{s}.npz') for s in [7,17,27]}
    names=list(nets)+['dex_vector_A','dex_vector_B'];records={n:[] for n in names};scales=[]
    tlength=lengths(model.rest);target_size=rest_size(model);previous=None;start=time.perf_counter()
    for k,row in enumerate(pairs):
        i=int(row['source_index']);ob=obs['points21_m'][i];key=(row['source_subject'],row['sequence'])
        if key!=previous:solvers={n:DexVector(model) for n in names[-2:]};previous=key
        order=names[k%len(names):]+names[:k%len(names)];scale=1.
        for name in order:
            if name in nets:result=ours_call(*nets[name],ob,tlength)
            else:
                extra=0.
                if name.endswith('_B'):
                    t=time.perf_counter();beta=data.infer_shape(ob);scale=target_size/rest_size(data.model(beta))
                    solvers[name].optimizer.scaling=scale;extra=time.perf_counter()-t
                result=solvers[name](ob);result['prep_s']+=extra
            records[name].append(result)
        scales.append(scale)
        if k%500==0:print('Custom',k,len(pairs),'elapsed_s',round(time.perf_counter()-start,1),flush=True)
    metadata={k:np.array([r[k] for r in pairs]) for k in ['pair_id','source_id','sequence','target_id']}
    metadata.update({k:np.array([int(r[k]) for r in pairs]) for k in ['source_index','source_subject','frame','target_index','target_subject']})
    metadata['input21']=obs['points21_m'][metadata['source_index']]
    for name,rows in records.items():
        fields={k:np.array([r[k] for r in rows]) for k in rows[0]};fields['total_s']=fields['prep_s']+fields['map_s']+fields['post_s']
        fields['scaling']=np.array(scales) if name.endswith('_B') else np.ones(len(rows))
        np.savez_compressed(directory/f'{name}.npz',**metadata,**fields)
    dump(directory/'complete.json',dict(n=len(pairs),methods=names,protocol_sha256=sha(p),outputs_sha256={p.name:sha(p) for p in directory.glob('*.npz')},wall_seconds=time.perf_counter()-start))
    print('Complete Custom',len(pairs),flush=True)


if __name__=='__main__':run_custom()
