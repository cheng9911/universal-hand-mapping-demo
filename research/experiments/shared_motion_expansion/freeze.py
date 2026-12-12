"""Write a protocol before formal training; reject accidental replacement."""
from common import *
from datetime import datetime,timezone

def main():
    if (OUT/'protocol.json').exists():raise FileExistsError('Protocol already frozen; use a new experiment directory to revise')
    d=dict(np.load(OUT/'data.npz'));sources={s:np.unique(d['subject'][d['split']==s]).tolist() for s in ['train','val','test']}
    assert len(sources['train'])==21 and sources['val']==[9]
    assert not set(sources['train'])&{10,11,24,25,26,9}
    assert d['small'].sum()==8247 and (d['split'][d['small']]=='train').all()
    assert len(set(d['ids']))==len(d['ids'])==18362
    assert len(d['ids'][d['usage']=='test_unseen'])==4053
    tgt=d['target_rest'];assert np.isfinite(tgt).all() and (lengths(tgt)>0).all()
    assert np.linalg.det(d['human_to_robot'])>0.999999
    assert np.max(abs(d['human_to_robot']@d['human_to_robot'].T-np.eye(3)))<1e-12
    frozen={p.name:sha(p) for p in [OUT/'manifest.json',OUT/'data.npz',OUT/'data_audit.json',OUT/'subject_usage.csv']}
    config=dict(version=1,frozen_utc=datetime.now(timezone.utc).isoformat(),data_files_sha256=frozen,seeds=[7,17,27],steps_per_run=12000,batch=128,hidden=[128,128],optimizer='historical NumPy MLP Adam, lr cosine 0.002 to 0.0002, weight_decay=1e-5',validation='subject9 all1796 frames x train targets0,4,8 + val9 + Custom; minimum coordinate RMSE at every500 steps',teacher='same corrected MANO local axis-angle on target rest skeleton; root identity; metres',inputs='MANO FK skeleton from fitted real poses, root orientation removed; no mesh or contact; q_c45 + target_lengths15; raw baseline uses same skeleton xyz48 + same target_lengths15',groups={'A':'historical8247 corrected identities;9 train source/target subjects;static source-target pair','B':'full12025;21 subjects;static source-target pair','C':'B with round-robin equal-subject sampling, no replacement within each subject cycle','D':'C plus target cycling and21 train-informed nonuniform edge-length skeleton augmentations','E':'D source xyz rather than q_c;63 inputs versus60; identical hidden dimensions, report parameter difference'},custom='known target in every group; 20% source assignments A/B/C or every fifth source visit D/E; training subjects only; URDF wrist-to-base positions and intra-finger lengths; native mean-human rest intra-finger directions and MANO local rotations; skeletal extension, not native beta mesh and not robot-axis proxy',test='all4053 strictly unseen-source frames x all21 train morphologies +5 unseen real morphologies +7 heldout synthetic morphologies +Custom; all488 seen-source test frames separately; Cartesian product no frame subsampling',stage2='same URDF active-space bounded least squares for A,D,E,oracle; all4053+488 frames; q=A u+b; independent frames zero initialization; 40 evaluations, analytic Jacobian; all active/passive position bounds; position+bone-vector objective; direct vector fixed-scale and automatic per-edge-scale geometric baselines separate',temporal='sequence and frame IDs available for all; capture timebase30--90fps not in local metadata, no fabricated physical timestamps or velocity/acceleration accuracy. Preserve frame order; report temporal evaluation limitation. Backend supports explicit dt for future timestamped input; synthetic dt tests are implementation checks only.',evaluation='coordinateRMSE mm, MPJPE, distal origins (not tips), per finger/source/target/morphology-distance, macro/micro, p95/max, bone deviation; single-frame warmup latency mean/p95/max; end-to-end reference same-pose Custom teacher transformed to robot frame',raw_joint_quality='raw unobserved zero points do not exclude valid MANO fits; valid joint mask only for annotation diagnostic',scope_exclusions=['grasp/contact/collision/force closure','RL/MPC','true fingertip/mesh claims','physical robot success'])
    dump(OUT/'protocol.json',config)
    dump(OUT/'stage2_protocol_amendment.json',dict(reason='Independent reachable-target test: TRF at zero bound stopped after2 evaluations with39.2636mm error.',change='Zero initialization clipped1% inside every active feasible interval for every independent-frame method.',evidence='robot_validation.json',selected_without_test='Reachable synthetic target generated at feasible URDF midpoint; no test data used.'))
    provenance={str(p):sha(p) for p in (ROOT/'experiments/shared_motion_expansion').glob('*.py')}
    # Fingerprint the implementations shipped with this checkout.
    for name in ['mapping_utils.py', 'train_shared_human_motion.py']:
        source = ROOT / 'scripts' / name
        provenance[str(source)] = sha(source)
    dump(OUT/'initial_code_provenance.json',provenance)
    print('FROZEN',sha(OUT/'protocol.json'),sources,'unseen4053 small8247 full12025; split and shape tests passed')
if __name__=='__main__':main()
