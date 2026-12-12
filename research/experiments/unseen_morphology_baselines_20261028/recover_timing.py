"""Repeat frozen timing with lossless diagnostics before the original assertion.

No mapper, data, checkpoint, timing scope or replay tolerance changes. The only
instrumentation runs after all timed calls and preserves outputs/times even if
the unchanged replay assertion fails. Earlier logs/freezes remain untouched.
"""
from pathlib import Path
import os,sys,json,hashlib,subprocess,datetime,traceback,fcntl

CODE=Path(__file__).resolve().parent
WORK=CODE.parents[1]/'work/unseen_morphology_baselines_20261028'


def instrumented(collection):
    from freeze_execution import verify_execution
    verify_execution()
    original=CODE/'benchmark_latency.py';source=original.read_text()
    assertion='    assert max(replay.values())<1e-6,replay'
    assert source.count(assertion)==1
    extra='''    # Recovery-only instrumentation, outside every timed call.
    diagnostic_prefix=prefix.with_name(prefix.name+'_recovery_diagnostic')
    np.savez_compressed(diagnostic_prefix.with_suffix('.npz'),seconds=times,names=np.array(names),pair_id=np.array([r['pair_id'] for r in rows]),**{'points_'+n:np.asarray(v) for n,v in predictions.items()})
    dump(diagnostic_prefix.with_suffix('.json'),dict(replay_max_abs_m=replay,n=len(rows),original_threshold_m=1e-6,passes_original_threshold=max(replay.values())<1e-6,output_sha256=sha(diagnostic_prefix.with_suffix('.npz')),instrumentation='recover_timing.py; only saves post-run diagnostics before unchanged assertion'))
'''
    scope={'__file__':str(original),'__name__':'timing_recovery_instrumented'}
    exec(compile(source.replace(assertion,extra+assertion),str(original),'exec'),scope)
    scope['run'](collection)


def main():
    lock=(WORK/'continuation.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=json.loads((WORK/'continuation_status.json').read_text())
    archive=WORK/'continuation_failure_20261028.json'
    if not archive.exists():archive.write_text(json.dumps(previous,indent=2)+'\n')
    def state(status,**kw):
        p=WORK/'continuation_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(status=status,pid=os.getpid(),updated_at=datetime.datetime.now().isoformat(),**kw),indent=2)+'\n');tmp.replace(p)
    # Finish the independent robot timing first; a further human replay
    # discrepancy must not prevent collection of unrelated evidence.
    jobs=[('latency_robot',[str(Path(__file__)),'--instrumented','robot']),('latency_main',[str(Path(__file__)),'--instrumented','main']),('verify_delivery',['verify_delivery.py','--require-complete']),('build_report',['build_report.py'])]
    env=os.environ.copy();env.update(PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR='/tmp/uhm_baseline_mpl')
    try:
        for name,args in jobs:
            state('running_recovery',stage=name,unchanged_replay_threshold_m=1e-6)
            with (WORK/f'continuation_logs/recovery_{name}.log').open('a') as log:
                subprocess.run([sys.executable,*args],cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        state('complete_artifacts',report=str(CODE/'results/REPORT.md'))
    except Exception as e:
        state('failed_recovery',stage=name,error=repr(e),diagnostics='latency/*_recovery_diagnostic.npz/json preserve complete rerun outputs and times');raise


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--instrumented':instrumented(sys.argv[2])
    else:main()
