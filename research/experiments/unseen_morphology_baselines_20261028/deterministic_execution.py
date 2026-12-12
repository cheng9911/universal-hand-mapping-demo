"""Re-execute affected evaluations with a fixed process hash seed.

All scientific implementations and their original freezes stay byte-identical.
Only output roots and the process environment change; completed learned outputs
are retained, while Vector results and all latency measurements are regenerated.
"""
from pathlib import Path
import os,sys,json,subprocess,datetime,hashlib,shutil,fcntl

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[1]
OLD=ROOT/'work/unseen_morphology_baselines_20261028'
NEW=ROOT/'work/unseen_morphology_deterministic_20261029'


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    assert os.environ.get('PYTHONHASHSEED')=='0'
    assert not NEW.exists(),'A deterministic run already exists; inspect it rather than replace it'
    NEW.mkdir()
    for p in OLD.iterdir():
        if p.is_file() and p.suffix in {'.json','.npz','.csv'} and p.name not in {'delivery_verification.json','continuation_status.json'}:
            (NEW/p.name).symlink_to(p)
    for name in ['assets','dependencies','upstream','ours_retrain','s2h_native_training','s2h_configs','s2h_native_data','downloads','human_urdf','official_mixhand']:(NEW/name).symlink_to(OLD/name,target_is_directory=True)
    reused={}
    for collection in ['main','self_diagnostic','custom','seen_cross_sequence']:
        out=NEW/'human_outputs'/collection;out.mkdir(parents=True)
        for p in (OLD/'human_outputs'/collection).glob('s2h*'):
            if p.suffix in {'.npz','.json'}:
                shutil.copy2(p,out/p.name);reused[str((out/p.name).relative_to(NEW))]=digest(p)
    (NEW/'control/outputs').mkdir(parents=True)
    for p in (OLD/'control').iterdir():
        if p.is_file() and p.name!='summary.json':(NEW/'control'/p.name).symlink_to(p)
    for p in (OLD/'control/outputs').iterdir():
        if p.name.startswith(('s2h','ours')):
            shutil.copy2(p,NEW/'control/outputs'/p.name);reused['control/outputs/'+p.name]=digest(p)
    (NEW/'execution_addendum.json').write_text(json.dumps(dict(
        created_at=datetime.datetime.now().isoformat(),pythonhashseed='0',
        reason='Official VectorOptimizer cache order uses unordered string sets; process hash randomization changed floating-point gradient reduction order. Causal cache-order intervention verified.',
        selection='Conventional zero hash seed preregistered in hashseed_hypothesis.json before controlled comparisons; not tuned by reference error.',
        changes=['Fixed process hash seed for every subprocess','Independent output directory','Recompute Vector evaluations and robot backends, then dedicated interleaved timing'],
        unchanged=['Upstream source','Objective/gradient','Network/checkpoint','Inputs and pairs','Limits and optimizer settings','Original1e-6m replay guard'],
        parent_execution_freeze_sha256=digest(OLD/'remaining_execution_freeze.json'),
        driver_sha256=digest(Path(__file__)),reused_learned_outputs_sha256=reused),indent=2)+'\n')


def configure():
    assert os.environ.get('PYTHONHASHSEED')=='0'
    import runtime
    runtime.WORK=NEW
    import target_models,custom_model
    target_models.WORK=NEW;custom_model.WORK=NEW
    import run_human_comparison,run_custom_comparison,run_control,robot_adapter,run_robot_comparison,analyze_human,benchmark_latency,verify_delivery,build_report
    modules=[target_models,custom_model,run_human_comparison,run_custom_comparison,run_control,robot_adapter,run_robot_comparison,analyze_human,benchmark_latency]
    for module in modules:module.WORK=NEW
    build_report.DEST=NEW/'report'
    from freeze_execution import verify_execution
    verify_execution()
    return {m.__name__:m for m in modules+[verify_delivery,build_report]}


def stage(name):
    m=configure()
    if name.startswith('human_'):
        c=name[6:]
        if c=='custom':m['run_custom_comparison'].run_custom()
        else:m['run_human_comparison'].run(c)
    elif name.startswith('control_'):m['run_control'].run(name[8:])
    elif name.startswith('robot_'):m['run_robot_comparison'].run(name[6:])
    elif name.startswith('analyze_'):
        c=name[8:]
        if c=='control':m['run_control'].analyze()
        elif c=='robot':m['run_robot_comparison'].analyze()
        else:m['analyze_human'].run(c)
    elif name.startswith('latency_'):m['benchmark_latency'].run(name[8:])
    elif name=='verify':m['verify_delivery'].run(require_complete=True)
    elif name=='report':m['build_report'].run()
    else:raise ValueError(name)


def run(resume=False):
    lock=(OLD/'continuation.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not resume:prepare()
    else:
        assert os.environ.get('PYTHONHASHSEED')=='0'
        previous=json.loads((NEW/'deterministic_status.json').read_text())
        assert previous['status']=='failed','Only a failed run can be resumed'
        stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
        shutil.copy2(NEW/'deterministic_status.json',NEW/f'status_before_resume_{stamp}.json')
        for name in ['downloads','human_urdf','official_mixhand']:
            if not (NEW/name).exists():(NEW/name).symlink_to(OLD/name,target_is_directory=True)
        (NEW/f'resume_{stamp}.json').write_text(json.dumps(dict(driver_sha256=digest(Path(__file__)),reason='Add missing read-only provenance resource links; no experiment stage had completed or produced predictions',previous_status=previous),indent=2)+'\n')
    logs=NEW/'logs';logs.mkdir(exist_ok=True)
    stages=['human_'+c for c in ['main','self_diagnostic','custom','seen_cross_sequence']]
    stages+=['control_dex_vector_A','control_dex_vector_B']
    stages+=['robot_'+n for n in ['reference_custom','ours_seed7','ours_seed17','ours_seed27','s2h_seed7','s2h_seed17','s2h_seed27','direct_dex_vector_A','direct_dex_vector_B','dex_vector_A','dex_vector_B']]
    stages+=['analyze_'+c for c in ['main','self_diagnostic','custom','seen_cross_sequence','control','robot']]
    stages+=['latency_main','latency_robot','verify','report']
    completed=previous['completed_stages'][:] if resume else []
    def status(state,**kw):
        p=NEW/'deterministic_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(status=state,pid=os.getpid(),updated_at=datetime.datetime.now().isoformat(),completed_stages=completed,**kw),indent=2)+'\n');tmp.replace(p)
    try:
        for name in stages:
            if name in completed:continue
            status('running',stage=name);print('Starting',name,flush=True)
            logfile=logs/f'{name}.log'
            if logfile.exists():logfile.rename(logs/f'{name}.before_resume_{stamp}.log')
            with logfile.open('x') as out:
                subprocess.run([sys.executable,str(Path(__file__)),'--stage',name],cwd=CODE,env=os.environ,stdout=out,stderr=subprocess.STDOUT,check=True)
            completed.append(name)
        status('complete',report=str(NEW/'report/REPORT.md'))
    except Exception as error:
        status('failed',stage=name,error=repr(error));raise


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--stage':stage(sys.argv[2])
    else:run(resume='--resume' in sys.argv)
