"""Fresh checks of coverage, no leakage, saved predictions and robot constraints."""
from common import *
from train import load_net,predict
from robot import Robot,validate
import platform,subprocess

def main():
    d=dict(np.load(OUT/'data.npz'));protocol=json.loads((OUT/'protocol.json').read_text());checks={}
    for name,expected in protocol['data_files_sha256'].items():assert sha(OUT/name)==expected,name
    checks['frozen_data_hashes']=True
    assert len(set(d['ids']))==18362 and (d['split']=='train').sum()==12025 and (d['split']=='val').sum()==1796 and (d['usage']=='test_unseen').sum()==4053
    assert set(d['subject'][d['usage']=='test_unseen'])=={10,11,24,25,26}
    assert not set(d['subject'][d['split']=='train'])&set(d['subject'][np.isin(d['usage'],['validation','test_unseen'])])
    assert len(np.unique(d['target_rest'].reshape(len(d['target_rest']),-1),axis=0))==len(d['target_rest'])
    checks['identity_split_and_distinct_targets']=True
    models=sorted(p for p in (OUT/'models').glob('*.npz') if not p.stem.endswith('_pairs'));assert len(models)==15
    for path in models:
        name=path.stem;meta=json.loads(path.with_suffix('.json').read_text());assert sha(path)==meta['model_sha256'];assert meta['data_sha256']==sha(OUT/'data.npz')
        pairs=np.load(path.parent/f'{name}_pairs.npz');exp=pairs['exposure'];assert exp.sum()==12000*128;assert exp[d['split']!='train'].sum()==0;assert exp[:,np.isin(d['target_group'],['test','val','aug_test'])].sum()==0
        expected=d['small'] if name.startswith('A') else d['split']=='train';assert np.array_equal(exp.sum(1)>0,expected)
        if name[0] in 'DE':assert (exp[expected]>0).sum(1).min()>=2
        best=min(meta['history'],key=lambda x:x['validation_coordinate_rmse_mm']);assert best['step']==meta['selected_step']
        z=np.load(OUT/'evaluation'/f'{name}_predictions.npz');si=z['source_indices'];ti=z['target_indices'];assert len(si)==4541 and len(ti)==34;assert np.array_equal(si,np.flatnonzero(d['split']=='test'))
        assert set(ti)==set(np.flatnonzero(np.isin(d['target_group'],['train','test','aug_test','custom'])))
        net,norm=load_net(path)
        for t in [0,len(ti)-1]:
            sample=si[::251];x=features(d['source'][sample],np.broadcast_to(lengths(d['target_rest'][ti[t]]),(len(sample),15)),name[0]=='E');yp=predict(net,norm,x)
            np.testing.assert_allclose(yp,z['prediction_m'][t,::251],atol=2e-8,rtol=1e-6)
        ci=int(np.flatnonzero(d['target_group'][ti]=='custom')[0]);mask=d['usage'][si]=='test_unseen';m=metrics(z['prediction_m'][ci,mask],z['reference_m'][ci,mask]);j=json.loads((OUT/'evaluation'/f'{name}.json').read_text());assert abs(m['coordinate_rmse_mm']-j['summary']['test_unseen_to_custom']['micro']['coordinate_rmse_mm'])<1e-4
    checks['all15_models_coverage_no_leakage_selection_prediction_metrics']=True
    robot=Robot();paths=sorted((OUT/'pipeline').glob('*.npz'));assert len(paths)==12,len(paths)
    for path in paths:
        z=dict(np.load(path));assert len(z['source_indices'])==4541 and np.isfinite(z['actual_stage2_input_m']).all();assert np.isnan(z['timestamp_seconds']).all()
        np.testing.assert_allclose(z['q_full'],z['u']@robot.A.T+robot.b,atol=1e-12)
        assert np.max(robot.full_lo-z['q_full'])<1e-10 and np.max(z['q_full']-robot.full_hi)<1e-10
        for k in range(0,len(z['u']),173):np.testing.assert_allclose(robot.forward(z['u'][k])[0],z['robot_points_m'][k],atol=1e-12)
        if path.stem[0] in 'ADE' and '_seed' in path.stem:
            pred=np.load(OUT/'evaluation'/f'{path.stem}_predictions.npz');ci=int(np.flatnonzero(d['target_group'][pred['target_indices']]=='custom')[0]);expected=pred['prediction_m'][ci]@d['human_to_robot'].T
            np.testing.assert_allclose(z['actual_stage2_input_m'],expected,atol=5e-8,rtol=1e-6)
            assert (z['stage1_decode_seconds']>0).all()
        j=json.loads(path.with_suffix('.json').read_text());mask=np.isin(z['subject'],[10,11,24,25,26]);m=metrics(z['robot_points_m'][mask],z['custom_reference_m'][mask]);assert abs(m['coordinate_rmse_mm']-j['robot_vs_custom_reference']['coordinate_rmse_mm'])<1e-10
        assert int((~z['solver_success']).sum())==j['nonconverged_frames']
    checks['all12_full_pipelines_inputs_FK_coupling_limits_errors']=True
    validate();checks['independent_robot_FK_jacobian_reachable_target_explicit_dt']=True
    hist=subprocess.run(['python3',str(ROOT/'scripts/verify_shared_motion_assets.py')],capture_output=True,text=True,check=True)
    checks['historical_assets_and_raw_files_unchanged']=json.loads(hist.stdout)
    for name in ['REPORT.md','stage1_comparison.png','by_subject.png','pipeline.gif','animation_manifest.json']:assert (OUT/'report'/name).is_file()
    from PIL import Image
    am=json.loads((OUT/'report/animation_manifest.json').read_text())
    with Image.open(OUT/'report/pipeline.gif') as im:
        assert im.n_frames==len(am['source_ids']);im.seek(im.n_frames-1);assert im.size[0]>100
    assert len(set(am['source_ids']))==len(am['source_ids'])
    checks['animation_frame_count_and_source_ids']=True
    original=Path('/home/rocos/sia/universal-hand-mapping')
    before=Path('/home/rocos/Documents/Codex/2026-10-27/vanilla-nominal-10-32-8-32-2/work/source_before_cleanup.json')
    if before.exists() and original.exists():
        baseline=json.loads(before.read_text())
        for filename,digest in baseline['modified_files'].items():assert sha(original/filename)==digest
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=original,text=True).strip();assert head==baseline['head']
        checks['original_HEAD_and_user_modified_plans_preserved']=True
    code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    dump(OUT/'final_code_provenance.json',code)
    result=dict(status='passed',checks=checks,models=15,test_pairs_per_model=4541*34,full_pipeline_runs=12,full_pipeline_frames_per_run=4541,limitations=['No physical-time continuity result without capture clocks','No mesh/fingertip/contact/real robot success claim','Teacher-based generalization,5 heldout source people'],python=platform.python_version(),platform=platform.platform(),protocol_sha256=sha(OUT/'protocol.json'),final_code_provenance_sha256=sha(OUT/'final_code_provenance.json'))
    dump(OUT/'verification.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
