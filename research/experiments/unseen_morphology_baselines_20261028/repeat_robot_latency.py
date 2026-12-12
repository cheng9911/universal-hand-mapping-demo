"""One requested full robot-latency repeat, with normal OS CPU scheduling."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time

CODE=Path(__file__).resolve().parent
ROOT=CODE.parents[1]
SOURCE=ROOT/'work/unseen_morphology_deterministic_20261029'
DEST=ROOT/'work/unseen_morphology_robot_latency_repeat_20261029'


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)


def read(p):
    try:return Path(p).read_text().strip()
    except OSError:return None


def telemetry(pid):
    status=read(f'/proc/{pid}/status') or ''
    return dict(time=now(),load_average=os.getloadavg(),cpu_pressure=read('/proc/pressure/cpu'),
                main_thread_schedstat=read(f'/proc/{pid}/schedstat'),
                cpu_stat=[l for l in Path('/proc/stat').read_text().splitlines() if l.startswith('cpu')],
                status=[l for l in status.splitlines() if l.startswith(('Threads:','Cpus_allowed_list:','voluntary_ctxt_switches:','nonvoluntary_ctxt_switches:'))])


def worker():
    # Deliberately do not set affinity or alter other user processes.
    assert os.environ['PYTHONHASHSEED']=='0'
    import deterministic_execution
    deterministic_execution.NEW=DEST
    modules=deterministic_execution.configure()
    dump(DEST/'worker_environment.json',dict(time=now(),pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),
         env={k:os.environ.get(k) for k in ['PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']}))
    modules['benchmark_latency'].run('robot')


def verify():
    import numpy as np
    old=json.loads((SOURCE/'latency/robot.json').read_text())
    new=json.loads((DEST/'latency/robot.json').read_text())
    assert new['n']==4053 and not new['smoke']
    assert set(old['methods'])==set(new['methods'])
    assert max(new['replay_max_abs_m'].values())<1e-6
    assert sha(DEST/'latency/robot.npz')==new['output_sha256']
    a=np.load(SOURCE/'latency/robot.npz');b=np.load(DEST/'latency/robot.npz')
    assert np.array_equal(a['pair_id'],b['pair_id']) and np.array_equal(a['names'],b['names'])
    rows=[];deadlines={};old_row=4036
    text=['# 机器人链路全量重复计时','',
          '按用户最新要求不绑定CPU，使用普通OS调度；不是CPU独占隔离测试。单线程、固定哈希种子、原预热和逐帧交错规则不变。一次完整重复，保留所有样本，不择优替换旧延迟。','',
          '完整链路从骨架观测到机器人求解/FK输出；不包含采集、骨架检测、通信和电机执行。单位ms，三元组依次为均值/P95/最大值。','',
          '|方法|预处理|映射|后处理|机器人后端|总墙钟|','|---|---:|---:|---:|---:|---:|']
    for j,n in enumerate(b['names']):
        for k,s in enumerate(b['stages']):
            v=b['seconds'][:,j,k]*1000;stats=new['methods'][n][s]
            assert np.allclose([v.mean(),np.quantile(v,.95),v.max()],[stats['mean'],stats['p95'],stats['max']],rtol=1e-12,atol=1e-12)
        text+=['|'+n+'|'+'|'.join(' / '.join(f'{v[k]:.4f}' for k in ['mean','p95','max']) for v in new['methods'][n].values())+'|']
        v=b['seconds'][:,j,-1]*1000
        deadlines[str(n)]=dict(over60hz=int((v>1000/60).sum()),over100hz=int((v>10).sum()))
        rows.append(dict(method=str(n),old_total_ms=old['methods'][n]['total_wall'],new_total_ms=new['methods'][n]['total_wall'],
                         old_outlier_row=old_row,old_outlier_pair_id=str(b['pair_id'][old_row]),
                         old_outlier_previous_ms=float(a['seconds'][old_row,j,-1]*1000),
                         old_outlier_repeat_ms=float(b['seconds'][old_row,j,-1]*1000),
                         new_worst_row=int(v.argmax()),new_worst_pair_id=str(b['pair_id'][v.argmax()]),deadlines=deadlines[str(n)]))
    setup=np.array([r['seconds'] for r in new['setup_events']])*1000
    text+=['',f'整组配置序列初始化另列：均值{setup.mean():.2f}ms，P95{np.quantile(setup,.95):.2f}ms，最大{setup.max():.2f}ms。冷启动未单独计时。','',
           '|方法|旧均值/P95/最大|本轮均值/P95/最大|原超时帧本轮耗时|超过60Hz帧数|','|---|---:|---:|---:|---:|']
    for r in rows:
        fmt=lambda v:' / '.join(f'{v[k]:.4f}' for k in ['mean','p95','max'])
        text+=[f'|{r["method"]}|{fmt(r["old_total_ms"])}|{fmt(r["new_total_ms"])}|{r["old_outlier_repeat_ms"]:.4f}|{r["deadlines"]["over60hz"]}/4053|']
    text+=['','输出重复一致性已核验，原1e-6m阈值不变。S2H预处理含旋转拟合，不等同于网络推理成本；直接Vector的机器人求解计入mapping。不得因本轮更快而删除旧轮；本轮仍是普通共享桌面环境，不能称为独占CPU的受控基准。']
    dump(DEST/'timing_verification.json',dict(time=now(),checks_passed=True,n=4053,replay_max_abs_m=new['replay_max_abs_m'],output_sha256=new['output_sha256'],comparisons=rows))
    (DEST/'TIMING_REPORT.md').write_text('\n'.join(text)+'\n')


def run():
    lock=(ROOT/'work/unseen_morphology_baselines_20261028/continuation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not DEST.exists(),'A repeat exists; do not start duplicate jobs'
    DEST.mkdir();(DEST/'logs').mkdir();(DEST/'latency').mkdir()
    for p in SOURCE.iterdir():
        if p.name in {'logs','latency','report','deterministic_status.json','delivery_verification.json'}:continue
        if p.is_file() and (p.name.startswith(('resume_','status_')) or p.suffix=='.log'):continue
        (DEST/p.name).symlink_to(p,target_is_directory=p.is_dir())
    dump(DEST/'repeat_protocol.json',dict(time=now(),scope='Full4053 robot frames, all8 configurations, one repeat; human-only timing unchanged',
         reason='User superseded CPU affinity request; repeat problematic robot timing group under ordinary scheduling',
         affinity='Unmodified inherited affinity',allowed_cpus=sorted(os.sched_getaffinity(0)),threads=1,pythonhashseed=0,
         no_retraining=True,no_sample_replacement=True,no_algorithm_change=True,source=str(SOURCE),
         code_sha256={n:sha(CODE/n) for n in ['benchmark_latency.py','repeat_robot_latency.py','deterministic_execution.py']},
         input_sha256={n:sha(SOURCE/n) for n in ['observations21.npz','custom_pairs.csv','remaining_execution_freeze.json']},
         prior_latency_sha256=sha(SOURCE/'latency/robot.json')))
    stage='robot'
    def status(state,**kw):dump(DEST/'repeat_status.json',dict(status=state,stage=stage,pid=os.getpid(),updated_at=now(),**kw))
    try:
        with (DEST/'logs/robot.log').open('x') as log,(DEST/'logs/telemetry.jsonl').open('x') as tele:
            child=subprocess.Popen([sys.executable,str(Path(__file__)),'--worker'],cwd=ROOT,env=os.environ,stdout=log,stderr=subprocess.STDOUT)
            status('running',child_pid=child.pid)
            while child.poll() is None:
                tele.write(json.dumps(telemetry(child.pid))+'\n');tele.flush();time.sleep(2)
            assert child.returncode==0,f'robot timing failed: exit{child.returncode}; see logs/robot.log'
        stage='verification';status('running');verify();status('complete',report=str(DEST/'TIMING_REPORT.md'))
    except Exception as exc:status('failed',error=repr(exc));raise


if __name__=='__main__':
    if '--worker' in sys.argv:worker()
    else:run()
