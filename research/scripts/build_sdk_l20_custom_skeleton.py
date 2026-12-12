#!/usr/bin/env python3
"""Build the SDK L20 human-topology Custom from a feasible reference FK report.

The historical zero-pose builder stays byte-for-byte intact. This variant uses
explicit reference positions when the SDK's yaw interval excludes zero.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import yaml

MANO_ORDER = [
    ('wrist', None),
    ('index_mcp', 'index_mcp_pitch'), ('index_pip', 'index_pip'), ('index_dip', 'index_dip'),
    ('middle_mcp', 'middle_mcp_pitch'), ('middle_pip', 'middle_pip'), ('middle_dip', 'middle_dip'),
    ('pinky_mcp', 'pinky_mcp_pitch'), ('pinky_pip', 'pinky_pip'), ('pinky_dip', 'pinky_dip'),
    ('ring_mcp', 'ring_mcp_pitch'), ('ring_pip', 'ring_pip'), ('ring_dip', 'ring_dip'),
    ('thumb_cmc', 'thumb_cmc_yaw'), ('thumb_mcp', 'thumb_mcp'), ('thumb_ip', 'thumb_ip'),
]
EDGES = [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),(0,10),(10,11),(11,12),(0,13),(13,14),(14,15)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--report',default='work/sdk_l20_offline_20261108/left_urdf_fk_report.json')
    ap.add_argument('--mapping',default='configs/linkerhand_l20_left_mano_mapping.yaml')
    ap.add_argument('--out',default='work/sdk_l20_offline_20261108/custom_skeleton.npz')
    args=ap.parse_args()
    report=json.loads(Path(args.report).read_text())
    mapping=yaml.safe_load(Path(args.mapping).read_text())
    joints=report['joints']
    pos=np.zeros((16,3),dtype=np.float64)
    axes=np.zeros((16,3),dtype=np.float64)
    source=[]
    pos[0]=0.0
    source.append('hand_base_link')
    axes[0]=[0,0,0]
    for i,(name,joint_name) in enumerate(MANO_ORDER[1:],start=1):
        if joint_name not in joints:
            raise KeyError(f'missing mapped joint {joint_name}')
        entry=joints[joint_name]
        pos[i]=np.asarray(entry.get('position_world_at_reference',entry['position_world_at_zero']),dtype=float)
        axes[i]=np.asarray(entry.get('axis_world_at_reference',entry['axis_world_at_zero']),dtype=float)
        source.append(joint_name)
    bone_vec=pos[np.asarray([j for _,j in EDGES])]-pos[np.asarray([i for i,_ in EDGES])]
    bone_lengths=np.linalg.norm(bone_vec,axis=1)
    bone_dirs=bone_vec/np.maximum(bone_lengths[:,None],1e-12)
    # These joints are mechanically present in the robot but compressed into the MANO thumb chain.
    thumb_aux_names=['thumb_cmc_roll','thumb_cmc_pitch']
    thumb_aux_pos=np.asarray([joints[x].get('position_world_at_reference',joints[x]['position_world_at_zero']) for x in thumb_aux_names],dtype=float)
    thumb_aux_axes=np.asarray([joints[x].get('axis_world_at_reference',joints[x]['axis_world_at_zero']) for x in thumb_aux_names],dtype=float)
    mimic=np.asarray([[x['multiplier'],x['offset']] for x in report['mimic_constraints']],dtype=float)
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,
        side='left', mano_model=report['mano'], joint_names=np.asarray([x[0] for x in MANO_ORDER]),
        source_joint_names=np.asarray(source), joint_positions=pos, joint_axes=axes,
        edges=np.asarray(EDGES,dtype=np.int64), bone_vectors=bone_vec, bone_lengths=bone_lengths,
        bone_directions=bone_dirs, thumb_aux_names=np.asarray(thumb_aux_names),
        thumb_aux_positions=thumb_aux_pos, thumb_aux_axes=thumb_aux_axes,
        mimic_constraints=mimic)
    summary={
        'side':'left','mano_joint_count':16,'source_joint_names':source,
        'bone_lengths_m':{f'{MANO_ORDER[a][0]}->{MANO_ORDER[b][0]}':float(l) for (a,b),l in zip(EDGES,bone_lengths)},
        'thumb_auxiliary_joints':thumb_aux_names,
        'mimic_constraints':report['mimic_constraints'],
        'mapping_file':str(args.mapping), 'output':str(out),
        'reference_active_angles_rad':report.get('reference_active_angles_rad',{}),
        'construction':'URDF-derived sizes and palm layout with human 16-joint topology; not a native MANO mesh or a measured anatomical fit',
    }
    Path(str(out).replace('.npz','.json')).write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(f'wrote {out}')
    print(f'joints={len(MANO_ORDER)} bones={len(EDGES)} thumb_aux={len(thumb_aux_names)}')
    print('bone length range (m):',float(bone_lengths.min()),float(bone_lengths.max()))
    print('thumb auxiliary:',','.join(thumb_aux_names))

if __name__=='__main__': main()
