"""Freeze remaining inference, timing and delivery without rewriting earlier freezes."""
import runtime
from human_model import *
from common import sha,dump
import json,importlib.metadata,platform,subprocess,datetime,sys

CODE=Path(__file__).parent


def verify_training():
    work=runtime.WORK;cfg=json.loads((work/'s2h_training_freeze.json').read_text())
    for name,h in cfg['code_sha256'].items():assert sha(CODE/name)==h,name
    for section in ['assets_sha256','configs_sha256']:
        for name,h in cfg[section].items():assert sha(work/name)==h,name
    integrity=json.loads((work/'upstream_integrity.json').read_text())
    for name,cfg in integrity.items():
        if not isinstance(cfg,dict):continue
        for p,record in cfg['core_files'].items():assert sha(work/'upstream'/name/p)==record['sha256'],(name,p)


def verify_execution():
    cfg=json.loads((runtime.WORK/'remaining_execution_freeze.json').read_text())
    for name,h in cfg['code_sha256'].items():assert sha(CODE/name)==h,name
    for name,h in cfg['input_sha256'].items():assert sha(runtime.WORK/name)==h,name
    verify_training()


def create():
    work=runtime.WORK;verify_training()
    if (work/'remaining_execution_freeze.json').exists():verify_execution();return
    packages=[]
    for p in importlib.metadata.distributions():
        packages.append(dict(name=p.metadata.get('Name'),version=p.version,location=str(p.locate_file(''))))
    dump(work/'dependency_inventory.json',dict(python=platform.python_version(),executable=sys.executable,
        platform=platform.platform(),machine=platform.machine(),cpu=subprocess.check_output(['lscpu'],text=True),
        distributions=sorted(packages,key=lambda p:(p['name'] or '',p['location'])),sys_path=sys.path,
        notes='Inventory includes system fallback distributions; runtime.py gives explicit import priority. Pure-Python pytorch3d transforms come from frozen source, not a pip wheel.'))
    files=['s2h_online.py','run_s2h_comparison.py','s2h_custom.py','custom_model.py','run_control.py','benchmark_latency.py','robot_adapter.py','run_robot_comparison.py','analyze_human.py','build_report.py','finish_experiment.py','verify_delivery.py','freeze_execution.py']
    inputs=['data_freeze.json','observations21.npz','target_geometry.npz','native_target_betas.npz','main_pairs.csv','self_diagnostic_pairs.csv','custom_pairs.csv','seen_cross_sequence_pairs.csv','seen_cross_sequence_protocol.json','custom21_geometry.npz','custom_s2h_geometry.npz','s2h_training_freeze.json','control/freeze.json','coordinate_provenance.npz']
    dump(work/'remaining_execution_freeze.json',dict(created_at=datetime.datetime.now().isoformat(),
        stage='Before any trained S2H test inference or dedicated latency run',
        active_methods=['ours','official Vector','Semantics2Hands'],postponed='DexPilot',
        s2h=dict(seeds=[7,17,27],checkpoint='Native validation selected after all100epochs; MANO metric for human targets, Mixamo metric for Custom',
            source='21 observed points -> fit_observation -> native ASM/TBS features',window=8,history='trailing observed frames, repeat first at sequence beginning; no future frames',
            custom='User-approved human Custom16 plus five rigid terminal markers, native skeletal head',
            A_B='Native normalized geometry; same settings under A and B, do not duplicate identical results'),
        timing='All16212main and4053robot samples, all methods interleaved and rotated,1thread,warm16trainobservations; no concurrent owntraining, setup separately reported; compare outputs against saved runs',
        code_sha256={p:sha(CODE/p) for p in files},input_sha256={p:sha(work/p) for p in inputs},
        no_test_tuning='No settings changed using observed test errors; additions are reporting, approved adapters and dedicated timing only.'))


if __name__=='__main__':create()
