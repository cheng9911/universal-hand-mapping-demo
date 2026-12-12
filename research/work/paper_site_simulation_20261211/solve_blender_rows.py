"""Make a five-row movie with canonical MANO meshes and fresh frozen-model retargeting."""
import argparse
import ctypes
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import subprocess

import numpy as np
from PIL import Image, ImageDraw

import explorer_data as ex
from motion import sha, frame
from six_hands import NovelHand, TRAINED, EXTERNAL, LABELS, ZeroShotDecoder, Model
from render_matrix import (Renderer, canvas, positions, camera_setup, PALETTE, gl, osmesa,
    font, DARK, SOFT, BLUE, PAPER, LINE, LEFT, RIGHT, MARGIN_Y, ROW_GAP,
    RGB_W, MESH_W, TILE_H, WIDTH, HEIGHT, CAPTIONS)

HERE=Path(__file__).resolve().parent
OUTPUT=HERE/'five-mano-six-hand-retargeting.mp4'
POSTER=HERE/'mano-matrix-poster.webp'
STORE=HERE/'blender_poses_long'
FRAMES=192
FPS=16
ALL=TRAINED+EXTERNAL
SIZES=(.05,.25,.50,.75,.95)
# Replace clips with abrupt changes in the source fit. Selection is based on
# the human motion only. It does not use robot tracking error.
PREVIEW_WINDOWS={
    'A': ('test/Capture0/ROM02_Interaction_2_Hand',21779,22139),
    'B': ('test/Capture1/ROM09_Interaction_Fingers_Touching',30633,30993),
    'C': ('test/Capture5/0287_pointingtowardsfeatures',51693,53043),
    'D': ('test/Capture6/0271_dh_leftfingercountindexpoint',46307,46892),
    'E': ('test/Capture7/0389_dh_nontouchROM',58988,60203),
}
CAPTIONS={**CAPTIONS,'A':'Finger flexion'}

def data_and_models():
    source=ex.ARCHIVE/'expansion/data.npz'
    archive=ex.ARCHIVE/'multi_robot_ik_revalidation_matched_20261030'
    protocol=json.loads((archive/'protocol.json').read_text())
    assert sha(source)==protocol['data_sha256']
    d=dict(np.load(source))
    mean=d['target_rest'][d['target_group']=='train'].mean(0)
    frozen=json.loads((ex.ROOT/'experiments/frozen_external_frontend_20261210/freeze.json').read_text())
    weights=ex.ARCHIVE/'multi_robot_condition_training_20261030/seed7/length_best.npz'
    front=ex.ROOT/'experiments/zero_shot_frontend_20261210/motion_clean.npz'
    assert sha(weights)==protocol['weights']['length_7']['sha256']
    assert sha(front)==next(v for f,v in frozen['hashes'].items() if Path(f).name==front.name)
    hands={h:ex.RobotMotion(h,protocol) for h in TRAINED}
    hands.update({h:NovelHand(h,frozen['targets'][h],mean) for h in EXTERNAL})
    return d,mean,hands,archive,weights,front

def shapes(data,md):
    train=data['usage']=='train'
    values=[]
    for sid in np.unique(data['subject'][train]):
        beta=data['beta'][train&(data['subject']==sid)].mean(0)
        v=md.template+np.einsum('vck,k->vc',md.shape_dirs,beta)
        j=md.jreg@v
        values.append((float(np.linalg.norm(j[1]-j[7])*1000.),int(sid),beta))
    values.sort(key=lambda r:r[0])
    return [values[round(q*(len(values)-1))] for q in SIZES]

def stable_samples(d,ix):
    # Filter only the interpolated MANO poses so the same source feeds all six hands.
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    local,_=ex.samples(d,ix)
    r=np.empty_like(local)
    for j in range(15):
        q=Rotation.from_matrix(local[:,j]).as_quat()
        flips=np.r_[1.,np.cumprod(np.where(np.sum(q[1:]*q[:-1],axis=1)<0,-1.,1.))]
        q=gaussian_filter1d(q*flips[:,None],1.15,axis=0,mode='nearest')
        r[:,j]=Rotation.from_quat(q).as_matrix()
    world=np.broadcast_to(np.eye(3),(len(r),16,3,3)).copy()
    for i in range(1,16):
        world[:,i]=world[:,ex.P[i]]@r[:,i-1]
    return r,world

def solve_row(row):
    d,mean,hands,archive,weights,front=data_and_models()
    md=ex.ManoData()
    name,person,sequence,ix=list(ex.selected_rows(d))[row]
    if name in PREVIEW_WINDOWS:
        sequence,lo,hi=PREVIEW_WINDOWS[name]
        ix=np.flatnonzero((d['usage']=='test_unseen') & (d['subject']==person)
                          & (d['sequence']==sequence) & (d['frame']>=lo) & (d['frame']<=hi))
        assert len(ix)>=8 and list(d['frame'][ix][[0,-1]])==[lo,hi]
    width,sid,beta=shapes(d,md)[row]
    ex.N=FRAMES
    local,world=stable_samples(d,ix)
    source,vertices=ex.source_mesh(md,beta,local,world)
    net=ex.restore(weights,'length')
    decoder=ZeroShotDecoder(front)
    metadata=dict(row=name,motion_source_subject=int(person),motion_sequence=sequence,
                  frame_ids=d['ids'][ix].tolist(),shape_source_train_subject=sid,
                  palm_width_mm=width,beta=beta.tolist(),source_frames=len(ix),display_frames=FRAMES,
                  rotation_interpolation='Slerp, source time resampled uniformly; light sign-aligned quaternion smoothing before retargeting',robots={})
    arrays={'vertices':vertices,'source_joints':source}
    for key in ALL:
        robot=hands[key]
        if key in TRAINED:
            rest=np.load(archive/key/'geometry.npz')['custom_rest_m']
            backend=ex.Robot(urdf=robot.path) if key=='linker' else Model(robot.path,[{'link':l,'offset':o} for l,o in robot.sites])
            transforms,stats=ex.fit_trained(key,robot,backend,net,rest,source)
        else:
            target=decoder.geometry(source,robot.rest)
            transforms,_,stats=robot.fit(target)
        assert all(np.isfinite(v).all() for v in transforms.values())
        arrays.update({key+'__'+link:value for link,value in transforms.items()})
        metadata['robots'][key]=stats
    np.savez_compressed(STORE/f'{name}.npz',**arrays)
    (STORE/f'{name}.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(name, f'{width:.1f} mm', 'sampled frames',len(ix),'rendered poses',FRAMES,flush=True)


if __name__=='__main__':
    STORE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(solve_row,range(5)))
