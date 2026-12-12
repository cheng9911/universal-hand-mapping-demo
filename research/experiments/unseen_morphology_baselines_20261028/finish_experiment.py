"""One-shot continuation of this experiment after the already-running training.

This is a local job, not a scheduler. A failed stage stops and records its exact
command/log; no baseline is silently skipped and no intermediate model is used.
"""
from pathlib import Path
import json,sys,os,time,subprocess,fcntl,datetime,traceback

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[1]
WORK=ROOT/'work/unseen_morphology_baselines_20261028'


def state(status,**fields):
    value=dict(status=status,updated_at=datetime.datetime.now().isoformat(),pid=os.getpid(),**fields)
    p=WORK/'continuation_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)


def alive(pid):
    path=Path(f'/proc/{pid}/cmdline')
    return path.exists() and b's2h_native_data.py' in path.read_bytes()


def run():
    lock=(WORK/'continuation.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.update(PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/uhm_baseline_mpl')
    jobs=json.loads((WORK/'s2h_training_processes.json').read_text());old=None
    while True:
        epochs={};live={}
        for job in jobs:
            seed=job['seed'];live[seed]=alive(job['pid'])
            try:epochs[seed]=json.loads((WORK/f's2h_native_training/seed{seed}/training_audit.json').read_text())['completed_epochs']
            except json.JSONDecodeError:epochs[seed]=-1
            if not live[seed] and epochs[seed]!=100:raise RuntimeError(f'Seed{seed} exited before100epochs; see {job["log"]}')
        state('waiting_for_training',completed_epochs=epochs,training_process_alive=live)
        if epochs!=old:print('Training progress',epochs,flush=True);old=epochs
        if all(v==100 for v in epochs.values()) and not any(live.values()):break
        time.sleep(30)
    from freeze_execution import verify_execution
    verify_execution()
    logs=WORK/'continuation_logs';logs.mkdir(exist_ok=True)
    commands=[]
    for seed in [7,17,27]:
        for collection in ['main','self_diagnostic','custom','seen_cross_sequence']:
            commands.append((f's2h_{seed}_{collection}',['-c',f'from run_s2h_comparison import run;run({seed},{collection!r})']))
        commands.append((f's2h_{seed}_control',['run_control.py','--method',f's2h_seed{seed}']))
        commands.append((f's2h_{seed}_robot',['run_robot_comparison.py','--method',f's2h_seed{seed}']))
    for collection in ['main','self_diagnostic','custom','seen_cross_sequence']:commands.append((f'analysis_{collection}',['analyze_human.py','--collection',collection]))
    commands += [('analysis_control',['run_control.py','--analyze']),('analysis_robot',['run_robot_comparison.py','--analyze']),
        ('latency_main',['benchmark_latency.py','--collection','main']),('latency_robot',['benchmark_latency.py','--collection','robot']),
        ('verify_delivery',['verify_delivery.py','--require-complete']),('build_report',['build_report.py'])]
    completed=[]
    for name,args in commands:
        state('running_evaluation',stage=name,completed_stages=completed,log=str(logs/f'{name}.log'))
        print('Starting',name,flush=True)
        with (logs/f'{name}.log').open('a') as log:subprocess.run([sys.executable,*args],cwd=CODE,env=os.environ,stdout=log,stderr=subprocess.STDOUT,check=True)
        completed.append(name)
    state('complete_artifacts',completed_stages=completed,report=str(CODE/'results/REPORT.md'),
        note='All declared jobs and integrity checks completed. Scientific conclusions remain limited to the frozen task, ideal observations and available subjects.')
    print('Completed all experiment artifacts',flush=True)


if __name__=='__main__':
    try:run()
    except Exception as error:
        previous=json.loads((WORK/'continuation_status.json').read_text()) if (WORK/'continuation_status.json').exists() else {}
        state('failed',error=repr(error),previous_stage=previous);traceback.print_exc();raise
