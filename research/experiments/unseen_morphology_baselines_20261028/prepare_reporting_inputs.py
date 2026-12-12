"""Offline provenance sidecars and the separately labelled seen-subject diagnostic."""
import runtime
from human_model import *
from common import sha,dump
from prepare_protocol import write_csv
import hashlib


def run():
    work=runtime.WORK;d=dict(np.load(ROOT/'work/expansion/data.npz'))
    p=work/'coordinate_provenance.npz'
    if not p.exists():
        np.savez_compressed(p,source_id=d['ids'],world_root_rotation=d['world_root_rotation'],world_wrist_m=d['world_wrist'],human_to_robot=d['human_to_robot'])
        dump(p.with_suffix('.json'),dict(sha256=sha(p),source_sha256=sha(ROOT/'work/expansion/data.npz'),
            purpose='Offline source-ID keyed provenance; never supplied to a mapper as local rotation truth',
            canonical='All methods observe root-centered, root-rotation-removed model21 in metres. No method estimates wrist pose.',
            world_embedding='For row vectors: canonical @ world_root_rotation.T + annotated world wrist. This embeds the model observation; it does not make it equal to raw observed joint annotations.',
            robot_embedding='canonical @ human_to_robot.T; no translation',
            physical_time='Unavailable; retain frame index and sequence identity only.'))
    p=work/'seen_cross_sequence_pairs.csv'
    if not p.exists():
        indices=np.flatnonzero(d['usage']=='test_seen_cross_sequence')
        assert len(indices)==488
        ordered=sorted(indices,key=lambda i:(int(d['subject'][i]),str(d['sequence'][i]),int(d['frame'][i]),str(d['ids'][i])))
        rows=[]
        for ti in np.flatnonzero(d['target_group']=='test'):
            ts=int(d['target_names'][ti].rsplit('_',1)[1])
            for i in ordered:
                key=str(d['ids'][i])+'->'+str(d['target_names'][ti])
                rows.append(dict(pair_id=hashlib.sha256(key.encode()).hexdigest(),source_index=int(i),source_id=str(d['ids'][i]),source_subject=int(d['subject'][i]),sequence=str(d['sequence'][i]),frame=int(d['frame'][i]),target_index=int(ti),target_id=str(d['target_names'][ti]),target_subject=ts))
        assert len(rows)==2440;write_csv(p,rows)
        dump(work/'seen_cross_sequence_protocol.json',dict(n=2440,source_frames=488,source_subjects=[0,1,12],targets=[10,11,24,25,26],
            pairs_sha256=sha(p),role='Separate diagnostic: seen source subjects in held-out sequences to all5 unseen targets. Never pooled with main unseen-source results.',
            method_settings='Reuse frozen main settings; no retraining or tuning. Added diagnostic does not change main pairs.'))


if __name__=='__main__':run()
