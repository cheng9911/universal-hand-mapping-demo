"""Coverage/provenance checks; passing is not evidence of scientific superiority."""
import runtime
from human_model import *
from common import sha,dump
from freeze_execution import verify_execution
import csv,json,argparse


def run(require_complete=False):
    verify_execution();work=runtime.WORK;methods=[f'{m}_seed{s}' for m in ['ours','s2h'] for s in [7,17,27]]+['dex_vector_A','dex_vector_B']
    checks=[];missing=[]
    for collection,n in [('main',16212),('self_diagnostic',4053),('custom',4053),('seen_cross_sequence',2440)]:
        rows=list(csv.DictReader((work/f'{collection}_pairs.csv').open()));ids=np.array([r['pair_id'] for r in rows]);assert len(ids)==n and len(set(ids))==n
        for method in methods:
            file=work/f'human_outputs/{collection}/{method}.npz'
            if not file.exists():missing.append(str(file.relative_to(work)));continue
            z=dict(np.load(file));assert np.array_equal(z['pair_id'],ids)
            for key in ['points','raw_q','input21','status','failed','fallback','prep_s','map_s','post_s','total_s','source_id','source_subject','sequence','frame','target_id']:assert len(z[key])==n,(file,key)
            assert np.all(z['total_s']>=0)
            ref=dict(np.load(work/f'analysis/{collection}/{method}_reference_metrics.npz'));assert np.array_equal(ref['pair_id'],ids)
            if method.startswith('s2h'):
                history=z['history_source_index'];assert np.array_equal(history[:,-1],z['source_index'])
                obs=dict(np.load(work/'observations21.npz'))
                assert np.all(obs['sequence'][history]==z['sequence'][:,None]);assert np.all(obs['frame'][history]<=z['frame'][:,None])
                done=json.loads(file.with_name(method+'_complete.json').read_text());assert sha(file)==done['output_sha256']
            else:
                done=json.loads(file.parent.joinpath('complete.json').read_text());assert sha(file)==done['outputs_sha256'][file.name]
            checks.append(dict(collection=collection,method=method,n=n,sha256=sha(file),nonfinite_output_rows=int((~np.isfinite(z['points']).all(axis=(1,2))).sum()),failure_rows=int(z['failed'].sum())))
    for method in methods:
        file=work/f'control/outputs/{method}.npz'
        if not file.exists():missing.append(str(file.relative_to(work)));continue
        z=dict(np.load(file));assert len(z['pair_id'])==5000;assert sha(file)==json.loads(file.with_suffix('.json').read_text())['output_sha256']
    for method in [m for m in methods if not m.startswith('dex')]+['direct_dex_vector_A','direct_dex_vector_B','reference_custom','dex_vector_A','dex_vector_B']:
        file=work/f'robot_outputs/{method}.npz'
        if not file.exists():missing.append(str(file.relative_to(work)));continue
        z=dict(np.load(file));assert len(z['pair_id'])==4053;assert sha(file)==json.loads(file.with_suffix('.json').read_text())['output_sha256']
        assert np.max(z['mimic_residual_rad'])<1e-10
        if not method.startswith('direct'):assert np.max(z['full_limit_violation_rad'])<1e-10
    for collection,n in [('main',16212),('robot',4053)]:
        p=work/f'latency/{collection}.json'
        if not p.exists():missing.append(str(p.relative_to(work)));continue
        z=json.loads(p.read_text());assert z['n']==n and not z['smoke'];assert max(z['replay_max_abs_m'].values())<1e-6
        assert sha(p.with_suffix('.npz'))==z['output_sha256']
    # Frozen legacy files must still match the original data protocol.
    frozen=json.loads((work/'data_freeze.json').read_text())
    for name,h in frozen['inherited_files_sha256'].items():assert sha(ROOT/'work/expansion'/name)==h,name
    result=dict(all_required_artifacts_present=not missing,missing=missing,checks=checks,
        scope='File coverage, pair identity, preserved failures, temporal causality, coupling, hashes, replay. Does not certify paper-equivalence or superiority.')
    dump(work/'delivery_verification.json',result)
    if require_complete:assert not missing,missing
    print('delivery verification:',len(checks),'human output sets;',len(missing),'missing',flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args();run(a.require_complete)
