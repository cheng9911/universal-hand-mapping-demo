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
STORE=HERE/'mano_matrix_poses'
FRAMES=120
FPS=24
ALL=TRAINED+EXTERNAL
SIZES=(.05,.25,.50,.75,.95)
# Replace clips with abrupt changes in the source fit. Selection is based on
# the human motion only. It does not use robot tracking error.
PREVIEW_WINDOWS={
    'A': ('test/Capture0/ROM02_Interaction_2_Hand',21977,22127),
    'B': ('test/Capture1/ROM09_Interaction_Fingers_Touching',30621,30771),
    'E': ('test/Capture7/0389_dh_nontouchROM',59618,59978),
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
    local,world=ex.samples(d,ix)
    source,vertices=ex.source_mesh(md,beta,local,world)
    net=ex.restore(weights,'length')
    decoder=ZeroShotDecoder(front)
    metadata=dict(row=name,motion_source_subject=int(person),motion_sequence=sequence,
                  frame_ids=d['ids'][ix].tolist(),shape_source_train_subject=sid,
                  palm_width_mm=width,beta=beta.tolist(),source_frames=len(ix),display_frames=FRAMES,
                  rotation_interpolation='Slerp, source time resampled uniformly',robots={})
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

def human_buffer(faces):
    vb,ib=map(int,gl.glGenBuffers(2))
    gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER,ib)
    tri=np.ascontiguousarray(faces,dtype=np.uint32)
    gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER,tri.nbytes,tri,gl.GL_STATIC_DRAW)
    return [('mano',0,vb,ib,tri.size,None)]

def update_human(parts,faces,vertices):
    face=vertices[faces]
    triangle_normals=np.cross(face[:,1]-face[:,0],face[:,2]-face[:,0])
    normals=np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normals,faces[:,i],triangle_normals)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    data=np.ascontiguousarray(np.c_[vertices,normals],dtype=np.float32)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER,parts[0][2])
    gl.glBufferData(gl.GL_ARRAY_BUFFER,data.nbytes,data,gl.GL_DYNAMIC_DRAW)

def poster_shell():
    img=canvas([])
    p=ImageDraw.Draw(img)
    p.rectangle((0,0,WIDTH,154),fill=PAPER)
    p.text((LEFT,35),'Five MANO shapes, six robot hands',font=font(62,'Serif'),fill=DARK)
    p.text((LEFT,115),'Each row uses a different MANO hand shape and action. All six outputs follow the same input frame.',font=font(28),fill=SOFT)
    x=list(positions())[0]
    p.rectangle((x-1,168,x+RGB_W+1,255),fill=PAPER)
    p.rounded_rectangle((x,172,x+RGB_W,215),radius=8,fill='#EDE2D8')
    p.text((x+RGB_W//2,194),'Source hand motion',font=font(23,'Bold'),fill='#6F4330',anchor='mm')
    p.text((x+RGB_W//2,242),'MANO mesh',font=font(27,'Bold'),fill=DARK,anchor='mm')
    for i in range(5):
        y=MARGIN_Y+i*(TILE_H+ROW_GAP)
        for j,left in enumerate(positions()):
            width=RGB_W if j==0 else MESH_W
            p.rectangle((left-1,y-1,left+width,y+TILE_H),outline=LINE,width=1)
    bottom=MARGIN_Y+5*(TILE_H+ROW_GAP)-4
    p.rectangle((0,bottom,WIDTH,HEIGHT),fill=PAPER)
    p.line((LEFT,bottom,RIGHT,bottom),fill=LINE,width=2)
    p.text((LEFT,bottom+19),'MANO inputs use resampled joint rotations and different shapes. Training-covered robots use the frozen length-conditioned model and constrained IK.',font=font(22),fill=SOFT)
    p.text((LEFT,bottom+52),'XHand and Wuji use a frozen geometry-conditioned decoder followed by visualization IK.',font=font(22),fill=SOFT)
    return img

def render(preview):
    _,mean,hands,_,_,_=data_and_models()
    faces=np.asarray(ex.ManoData().faces)
    clips=[]
    metadata=[]
    for name in 'ABCDE':
        meta=json.loads((STORE/f'{name}.json').read_text())
        d=dict(np.load(STORE/f'{name}.npz'))
        clips.append((name,None,None,None,None,
                      {h:({a.split('__',1)[1]:b for a,b in d.items() if a.startswith(h+'__')},) for h in ALL},
                      d['vertices']))
        metadata.append(meta)
    engine=Renderer(MESH_W,TILE_H)
    parts={h:engine.load(hands[h].tree,hands[h].path) for h in ALL}
    views,proj=camera_setup(hands,clips,parts,frame(mean))
    mano=human_buffer(faces)
    v=np.eye(4)
    v[:3,:3]=views['linker'][:3,:3]
    hp=np.concatenate([c[6] for c in clips]).reshape(-1,3)@v[:3,:3].T
    v[:3,3]=-(hp.max(0)+hp.min(0))/2
    assert np.max(np.abs((hp+v[:3,3])[:,:2] * proj.diagonal()[:2]))<.93
    shell=poster_shell()
    xs=list(positions())
    ink='#543627'
    f=font(21,'Bold')
    detail=font(18)
    def image(i):
        out=shell.copy()
        pen=ImageDraw.Draw(out)
        for row,clip in enumerate(clips):
            key=clip[0]
            y=MARGIN_Y+row*(TILE_H+ROW_GAP)
            update_human(mano,faces,clip[6][i])
            gl.glClearColor(.965,.946,.925,1.0)
            pen.rectangle((xs[0],y,xs[0]+RGB_W-1,y+TILE_H-1),fill=(246,241,236))
            hand=engine.draw(mano,{'mano':np.eye(4)},(.73,.44,.31),v,proj)
            out.paste(hand,(xs[0]+(RGB_W-MESH_W)//2,y))
            gl.glClearColor(.961,.970,.978,1.)
            for j,h in enumerate(ALL,1):
                robot=hands[h]
                pose={link:robot.to_human@matrix[i] for link,matrix in clip[5][h][0].items()}
                pic=engine.draw(parts[h],pose,PALETTE[h],views[h],proj)
                out.paste(pic,(xs[j],y))
            pen.text((xs[0]+14,y+TILE_H-35),f'{key}  {CAPTIONS[key]}',font=f,fill=ink)
            pen.text((xs[0]+RGB_W-14,y+TILE_H-32),f'{metadata[row]["palm_width_mm"]:.1f} mm palm',font=detail,fill=ink,anchor='rt')
        return out
    for i in ((26,58,84) if preview else (26,)):
        image(i).save(HERE/f'mano-preview-{i:03}.webp',quality=94)
    if not preview:
        image(26).save(POSTER,quality=92)
        p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}',
            '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-threads','6','-crf','19',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(OUTPUT)],stdin=subprocess.PIPE)
        try:
            for i in range(FRAMES):
                p.stdin.write(image(i).tobytes())
                if i%24==0:print('video frame',i,'/',FRAMES,flush=True)
        finally:
            p.stdin.close()
        assert p.wait()==0
    engine.close()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stage',choices=['solve','preview','video'])
    a.add_argument('--rows',default='ABCDE')
    args=a.parse_args()
    if args.stage=='solve':
        STORE.mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(pool.map(solve_row,['ABCDE'.index(r) for r in args.rows]))
    else:
        render(args.stage=='preview')
