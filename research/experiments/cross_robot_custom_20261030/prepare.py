"""Freeze geometry and test protocol before any accuracy evaluation."""
from audit import *
from common import P,FINGERS,frame,dirs,lengths,reconstruct,dump
import argparse,platform,os
BASE=ROOT/'work/unseen_morphology_baselines_20261028'
def train_geometry(d):
    rest=d['target_rest'][d['target_group']=='train'];mean=rest.mean(0)
    sys.path.insert(0,str(ROOT/'experiments/unseen_morphology_baselines_20261028'))
    from human_model import ManoData
    md=ManoData();bs=np.load(BASE/'native_target_betas.npz');ratios=[]
    for i,b in zip(bs['target_index'],bs['beta']):
        if d['target_group'][i]!='train':continue
        m=md.model(b);l=lengths(m.rest);tip=np.linalg.norm(m.tips-m.rest[[3,6,9,12,15]],axis=-1)
        middle=l[[2,5,8,11,14]];ratios.append(middle/(middle+tip))
    return mean,np.mean(ratios,axis=0)
def sites_for(name,m,ratios,virtual):
    sites=[dict(link=m.root,offset=[0,0,0],semantic='wrist',kind='root')]
    if name=='svh':
        chains=[['left_hand_Index_Finger_Proximal','left_hand_Index_Finger_Distal','left_hand_j14'],['left_hand_Middle_Finger_Proximal','left_hand_Middle_Finger_Distal','left_hand_j15'],['left_hand_Pinky','left_hand_j13','left_hand_j17'],['left_hand_Ring_Finger','left_hand_j12','left_hand_j16'],['left_hand_Thumb_Opposition','left_hand_Thumb_Flexion','left_hand_j3']]
        for f,chain in zip(FINGERS,chains):
            sites += [m.joint_site(j,semantic=f'{f}_{k+1}',kind='joint_origin') for k,j in enumerate(chain)]
        return sites
    if not virtual:raise RuntimeError('Virtual marker definition requires explicit user confirmation')
    for k,f in enumerate(FINGERS):
        if name=='inspire' and f=='thumb':
            chain=['thumb_proximal_yaw_joint','thumb_proximal_pitch_joint','thumb_intermediate_joint']
            sites += [m.joint_site(j,semantic=f'{f}_{v+1}',kind='joint_origin') for v,j in enumerate(chain)]
        else:
            chain=[f'{f}_proximal_joint',f'{f}_intermediate_joint'] if name=='inspire' else [f'{f}_q1',f'{f}_q2']
            sites += [m.joint_site(j,semantic=f'{f}_{v+1}',kind='joint_origin') for v,j in enumerate(chain)]
            tip=m.joints[m.idx[f'{f}_tip_joint']]
            assert tip['parent']==sites[-1]['link']
            sites.append(dict(link=tip['parent'],offset=(ratios[k]*np.array(tip['origin_xyz'])).tolist(),semantic=f'{f}_3',kind='virtual_distal_origin',fraction_of_tip_offset=float(ratios[k]),tip_joint=tip['name']))
    return sites

def prepare(name,virtual=False):
    out=OUT/name;out.mkdir(exist_ok=True)
    if (out/'protocol.json').exists():return
    d=dict(np.load(ROOT/'work/expansion/data.npz'));mean,ratios=train_geometry(d)
    m=Model(PATHS[name]);m.set_sites(sites_for(name,m,ratios,virtual));validation=m.validate()
    robotrest=m.forward(m.zero)[0];C=frame(robotrest)@frame(mean).T;rb=robotrest@C
    custom=np.zeros((16,3))
    for j in range(1,16):custom[j]=rb[j] if P[j]==0 else custom[P[j]]+dirs(mean)[j-1]*lengths(robotrest)[j-1]
    lengthcontrol=reconstruct(dirs(mean),lengths(custom))
    tr=d['target_rest'][np.isin(d['target_group'],['train','aug_train','custom'])];low=lengths(tr).min(0);high=lengths(tr).max(0);l=lengths(custom)
    ids=np.flatnonzero(d['usage']=='test_unseen');assert len(ids)==4053 and set(d['subject'][ids])=={10,11,24,25,26}
    np.savez_compressed(out/'geometry.npz',custom_rest_m=custom,robot_rest_m=robotrest,human_to_robot=C,length_only_control_rest_m=lengthcontrol,train_mean_rest_m=mean,target_lengths_m=l,training_length_min_m=low,training_length_max_m=high,virtual_marker_ratios=ratios)
    oldcustom=d['target_rest'][d['target_group']=='custom'][0]
    report=m.audit();report.update(validation=validation,custom_bone_lengths_mm=(l*1000).tolist(),edges_outside_training_range=np.flatnonzero((l<low)|(l>high)).tolist(),palm_direction_difference_deg=np.rad2deg(np.arccos(np.clip((dirs(custom)*dirs(mean)).sum(1),-1,1))).tolist(),root_definition='URDF root origin; no fitted/recentered palm translation',neutral_definition='independent zero clipped to feasible limits; affine mimic offsets retained',semantic_point_note='16 human-tree sites; no tip is relabeled as a joint. All virtual sites explicitly marked. Thumb uses first three noncoincident joint origins along its chain.',custom_construction='same as historical prepare.py: robot-aligned wrist-to-MCP vectors; training-mean human directions for remaining bones with robot-derived segment lengths',training_target_descriptor_collision_rest_mpjpe_mm=float(np.linalg.norm(custom-lengthcontrol,axis=-1).mean()*1000))
    dump(out/'geometry_audit.json',report)
    protocol=dict(hand=name,urdf=str(PATHS[name]),urdf_sha256=sha(PATHS[name]),geometry_sha256=sha(out/'geometry.npz'),data_sha256=sha(ROOT/'work/expansion/data.npz'),weights={str(seed):sha(BASE/f'ours_retrain/models/D_seed{seed}.npz') for seed in [7,17,27]},source_count=len(ids),subjects=[10,11,24,25,26],source_indices=ids.tolist(),source_id_sha256=hashlib.sha256('\n'.join(d['ids'][ids]).encode()).hexdigest(),training='none; unchanged weights and normalization, no target-specific tuning',virtual_markers_authorized=virtual,reference='same local articulation FK on Custom; offline only',length_only_control='same target lengths and network predictions; all rest directions from mean training human, isolates missing target-direction information',solver='inherited Robot.solve hybrid; max_nfev40, ftol1e-7 xtol1e-7 gtol1e-8, independent frames, same objective and initialization; original URDF coupling and all limits retained',timing='single canonical input frame, 20 warmups per route, alternating seed order per frame; includes features, decode, rigid conversion, IK; excludes acquisition/canonicalization, model initialization and offline reference; shared desktop no CPU affinity; diagnostic latency, not a new controlled benchmark',code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},python=platform.python_version(),numpy=np.__version__,threads={k:os.getenv(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONHASHSEED']})
    dump(out/'protocol.json',protocol)
    print(name,'prepared',len(m.declared_active),len(m.active),'OOD edges',report['edges_outside_training_range'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--hands',nargs='+',default=['svh']);ap.add_argument('--virtual-markers-authorized',action='store_true');a=ap.parse_args()
    for n in a.hands:prepare(n,a.virtual_markers_authorized)
