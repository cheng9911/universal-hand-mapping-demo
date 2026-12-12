"""Deduplicate local data, repair identities, audit conventions and freeze data."""
from common import *
from collections import defaultdict,Counter
import csv,gc

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():raise FileExistsError('Frozen experiment exists; use a fresh output directory for new data preparation')
    base=ROOT/'data/public/interhand/annotations/annotations'
    sm={}
    for line in (base/'subject.txt').read_text().splitlines():
        if line.startswith('#'):continue
        v=line.split()
        for loc in v[1:-1]:sm[loc]=int(v[0])
    old=np.load(ROOT/'artifacts/interhand_unified_human_to_custom_mano.npz')
    def sig(p,b):return hashlib.sha256(np.r_[np.asarray(p).reshape(-1),np.asarray(b)].astype('float64').tobytes()).hexdigest()
    olds={(str(f),sig(t,b)) for f,t,b in zip(old['sequence_id'],old['theta_h'],old['beta_h'])}
    records={};small_ids=set();inputs={};duplicate_counts=Counter()
    for split in ['train','val','test']:
        for origin in ['machine_annot','human_annot']:
            path=base/origin/f'InterHand2.6M_{split}_MANO.json'
            if not path.exists():continue
            inputs[str(path.relative_to(ROOT))]=sha(path)
            d=json.loads(path.read_text())
            for c,frames in d.items():
                for f,hands in frames.items():
                    v=hands.get('left')
                    if not v or len(v.get('pose',[]))!=48:continue
                    key=f'{split}/Capture{c}/{f}/left'
                    sid=sm[f'{split}/Capture{c}']
                    if split=='train' and (f,sig(v['pose'],v['shape'])) in olds:small_ids.add(key)
                    if key in records:duplicate_counts[split]+=1
                    records[key]=dict(id=key,subject=sid,split=split,capture=str(c),frame=int(f),origin=origin,pose=v['pose'],beta=v['shape'],trans=v.get('trans',[0,0,0]))
            del d;gc.collect()
    assert len(small_ids)==len(olds)==8247
    # Image metadata is used only to identify genuine sequences, not as repeated samples.
    meta=defaultdict(set)
    for split in ['train','val','test']:
        for origin in ['machine_annot','human_annot']:
            path=base/origin/f'InterHand2.6M_{split}_data.json'
            if not path.exists():continue
            print('metadata',path.name,origin,flush=True)
            inputs[str(path.relative_to(ROOT))]=sha(path)
            d=json.loads(path.read_text())
            for im in d['images']:
                key=f"{split}/Capture{im['capture']}/{im['frame_idx']}/left"
                if key in records:meta[key].add(im['seq_name'])
            del d;gc.collect()
    # Retrieve original world coordinates once, using the same priority as pose annotations.
    raw={};rawvalid={};leftmap=[41,28,27,26,32,31,30,40,39,38,36,35,34,24,23,22]
    for split in ['train','val','test']:
        for origin in ['machine_annot','human_annot']:
            path=base/origin/f'InterHand2.6M_{split}_joint_3d.json'
            if not path.exists():continue
            inputs[str(path.relative_to(ROOT))]=sha(path)
            d=json.loads(path.read_text())
            for c,frames in d.items():
                for f,v in frames.items():
                    key=f'{split}/Capture{c}/{f}/left'
                    if key in records:
                        raw[key]=np.asarray(v['world_coord'],float)[leftmap]/1000
                        rawvalid[key]=np.asarray(v.get('joint_valid',np.ones(42))).reshape(-1)[leftmap]>0
            del d
    rows=sorted(records.values(),key=lambda r:(r['split'],int(r['capture']),r['frame']))
    m=load_corrected();manifest=[];keep=[];counts=defaultdict(Counter)
    for r in rows:
        sid=r['subject'];cnt=counts[(r['split'],sid)];cnt['candidate']+=1
        pose=np.asarray(r['pose']).reshape(16,3);beta=np.asarray(r['beta']);rest=mano_rest_joints(m,beta);jraw=raw.get(r['id'])
        reason=''
        if not np.isfinite(np.r_[pose.ravel(),beta,rest.ravel()]).all():reason='nonfinite_mano'
        elif (lengths(rest)<1e-5).any() or (lengths(rest)>.25).any():reason='degenerate_or_over_250mm_mano_bone'
        # Raw invisible joints can be zero; do not reject a valid fitted MANO sample.
        raw_quality='usable' if jraw is not None and np.isfinite(jraw).all() and np.linalg.norm(jraw-jraw[0],axis=1).max()<=.4 and lengths(jraw).max()<=.25 else 'incomplete_or_outlier_raw_joints'
        seqs=sorted(meta[r['id']]);seq=f"{r['split']}/Capture{r['capture']}/{seqs[0]}" if len(seqs)==1 else ''
        usage='train' if r['split']=='train' else 'validation' if r['split']=='val' else 'test_unseen' if sid in [10,11,24,25,26] else 'test_seen_cross_sequence'
        entry={k:r[k] for k in ['id','subject','split','capture','frame','origin']};entry.update(sequence=seq,sequence_candidates=seqs,small=r['id'] in small_ids,usage=usage,kept=not reason,filter_reason=reason,raw_joint_quality=raw_quality)
        manifest.append(entry)
        if reason:cnt[reason]+=1;continue
        cnt['retained']+=1;r.update(rest=rest,raw=jraw,rawvalid=rawvalid.get(r['id'],np.zeros(16,bool)),sequence=seq,usage=usage,small=entry['small']);keep.append(r)
    theta=np.array([r['pose'] for r in keep]).reshape(-1,16,3);theta[:,1:]+=m['mean'];world=rotations(theta)
    rests=np.array([r['rest'] for r in keep]);source=pose_from_rot(world,rests)
    subjects=np.array([r['subject'] for r in keep]);splits=np.array([r['split'] for r in keep]);betas=np.array([r['beta'] for r in keep])
    # Independent homogeneous-transform recursion and unit/edge checks, all samples.
    local=Rotation.from_rotvec(theta.reshape(-1,3)).as_matrix().reshape(-1,16,3,3)
    T=np.broadcast_to(np.eye(4),(len(keep),16,4,4)).copy()
    for j in range(1,16):
        a=np.broadcast_to(np.eye(4),(len(keep),4,4)).copy();a[:,:3,:3]=local[:,j];a[:,:3,3]=rests[:,j]-rests[:,P[j]];T[:,j]=T[:,P[j]]@a
    fke=float(abs(T[:,:,:3,3]-source).max());ble=float(abs(lengths(source)-lengths(rests)).max())
    assert fke<1e-12 and ble<1e-12
    rawj=np.array([r['raw'] for r in keep]);rootR=Rotation.from_rotvec(theta[:,0]).as_matrix()
    root_aligned=np.einsum('bji,bkj->bki',rootR,rawj-rawj[:,:1])
    uncorrected=theta.copy();uncorrected[:,1:]-=m['mean'];oldfk=pose_from_rot(rotations(uncorrected),rests)
    valid=np.array([r['rawvalid'] for r in keep]);valid &= valid[:,:1]
    errors=np.linalg.norm(source-root_aligned,axis=-1)*1000
    older=np.linalg.norm(oldfk-root_aligned,axis=-1)*1000
    diagnostic={'valid_annotated_joints':int(valid.sum()),'mean_added_median_valid_joint_error_mm':float(np.median(errors[valid])),'mean_omitted_median_valid_joint_error_mm':float(np.median(older[valid]))}

    # Subject morphologies never pool train and test; seen-test target means are omitted.
    target_rest=[];target_names=[];target_group=[]
    for split in ['train','val','test']:
        for sid in np.unique(subjects[splits==split]):
            if split=='test' and sid not in [10,11,24,25,26]:continue
            mask=(subjects==sid)&(splits==split)
            target_rest.append(mano_rest_joints(m,betas[mask].mean(0)));target_names.append(f'{split}_subject_{sid}');target_group.append(split)
    target_rest=np.array(target_rest);target_rest-=target_rest[:,:1]
    tr=target_rest[np.array(target_group)=='train'];meanrest=tr.mean(0)
    robot=np.load(ROOT/'artifacts/custom_mano_left_skeleton.npz')['joint_positions'];robot-=robot[:1]
    human_to_robot=frame(robot)@frame(meanrest).T
    custom=np.zeros((16,3));rb=robot@human_to_robot
    for j in range(1,16):
        if P[j]==0:custom[j]=rb[j]
        else:custom[j]=custom[P[j]]+dirs(meanrest)[j-1]*lengths(robot)[j-1]
    target_rest=np.concatenate([target_rest,custom[None]])
    target_names.append('custom_urdf_sized_human_skeleton');target_group.append('custom')
    # Train-informed independent edge-length augmentations; directions/topology remain human.
    l=lengths(tr);low=l.min(0);high=l.max(0)
    aug_params=[]
    for group,n,seed in [('aug_train',21,20261027),('aug_test',7,20261028)]:
        rng=np.random.default_rng(seed)
        for i in range(n):
            bi=int(rng.integers(len(tr)));new_l=rng.uniform(low,high);r=reconstruct(dirs(tr[bi]),new_l)
            target_rest=np.concatenate([target_rest,r[None]]);target_names.append(f'{group}_{i:02}');target_group.append(group)
            aug_params.append(dict(name=target_names[-1],base_training_target=bi,edge_lengths_m=new_l.tolist(),seed=seed))
    dump(OUT/'manifest.json',manifest)
    fields=['split','subject','candidate','retained','filtered','usage','small_retained']
    with (OUT/'subject_usage.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for (sp,sid),c in sorted(counts.items()):w.writerow(dict(split=sp,subject=sid,candidate=c['candidate'],retained=c['retained'],filtered=c['candidate']-c['retained'],usage=next(r['usage'] for r in keep if r['split']==sp and r['subject']==sid),small_retained=sum(r['small'] and r['subject']==sid and r['split']==sp for r in keep)))
    np.savez_compressed(OUT/'data.npz',source=source,world_rotations=world,theta=theta,beta=betas,rest=rests,raw_world=rawj,raw_joint_valid=valid,world_root_rotation=rootR,world_wrist=rawj[:,0],ids=np.array([r['id'] for r in keep]),subject=subjects,split=splits,usage=np.array([r['usage'] for r in keep]),small=np.array([r['small'] for r in keep]),sequence=np.array([r['sequence'] for r in keep]),frame=np.array([r['frame'] for r in keep]),target_rest=target_rest,target_names=np.array(target_names),target_group=np.array(target_group),human_to_robot=human_to_robot)
    audit=dict(counts={f'{sp}/subject_{s}':dict(c) for (sp,s),c in counts.items()},duplicate_overrides_human_priority=dict(duplicate_counts),historical_small_matched=len(small_ids),historical_small_retained=sum(r['small'] for r in keep),fk_max_abs_m=fke,bone_length_max_abs_m=ble,alignment_diagnostic=diagnostic,missing_or_ambiguous_sequence=sum(not r['sequence'] for r in keep),left_shapedirs_x_discrepancy=0.0003668262320637405,augmented_targets=aug_params,train_edge_range_m=[low.tolist(),high.tolist()],input_hashes=inputs)
    dump(OUT/'data_audit.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ['input_hashes','augmented_targets','train_edge_range_m','counts']},indent=2),flush=True)
    print('retained',Counter(splits),'subjects',np.unique(subjects[splits=='train']),flush=True)

if __name__=='__main__':main()
