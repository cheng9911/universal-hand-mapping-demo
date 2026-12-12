"""Build local 3D motion assets from clean MANO geometry and the fixed retargeting checkpoints."""
import json
from pathlib import Path
import sys
import os
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from layout_plan import selected_rows
from motion import ARCHIVE, ROOT, RobotMotion, P, frame, pose_from_rot, origin, vector, sha
from six_hands import NovelHand, TRAINED, EXTERNAL, LABELS, ZeroShotDecoder, Model
from human_model import ManoData

HERE=Path(__file__).resolve().parent
OUT=ROOT/'paper/project-site/dist/assets/explorer'
MODEL_DIR=ROOT/'experiments/multi_robot_condition_training_20261030'
sys.path.insert(0,str(MODEL_DIR))
from train_compare import restore, infer
from robot import Robot

FPS=20
N=72
MOTION_LABELS={'A':'Range of motion','B':'Finger interaction','C':'Pointing','D':'Finger counting','E':'Non-contact motion'}
HANDS=TRAINED+EXTERNAL
COLORS={'human':'#ba7460','linker':'#557ca2','inspire':'#5e8c9f','ability':'#3d8a7f',
        'svh':'#737e9a','xhand':'#af7d45','wuji':'#a08663'}

def f32(a): return np.ascontiguousarray(a,dtype='<f4')
def u32(a): return np.ascontiguousarray(a,dtype='<u4')
def put(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')

def get_shapes(data, md):
    train=data['usage']=='train'
    rows=[]
    for sid in np.unique(data['subject'][train]):
        beta=data['beta'][train & (data['subject']==sid)].mean(axis=0)
        vertex=md.template+np.einsum('vck,k->vc',md.shape_dirs,beta)
        rest=md.jreg @ vertex
        width=np.linalg.norm(rest[1]-rest[7])*1000.
        rows.append((float(width),int(sid),beta))
    rows.sort(key=lambda x:x[0])
    return [(key,title,*rows[round(q*(len(rows)-1))]) for key,title,q in
            [('small','Small',.12),('medium','Medium',.50),('large','Large',.90)]]

def source_mesh(md,beta,local,world):
    neutral=md.template+np.einsum('vck,k->vc',md.shape_dirs,beta)
    rest=md.jreg @ neutral
    neutral=neutral-rest[0]
    rest=rest-rest[0]
    pts=pose_from_rot(world,rest)
    pose_delta=np.einsum('vck,tk->tvc',md.pose_dirs,(local-np.eye(3)).reshape(len(world),135))
    transforms=np.einsum('vj,tjab->tvab',md.weights,world)
    translations=np.einsum('vj,tja->tva',md.weights,pts-np.einsum('tjab,jb->tja',world,rest))
    posed=np.einsum('tvab,tvb->tva',transforms,neutral+pose_delta)+translations
    return pts,posed

def samples(data,ix):
    n=len(ix)
    local=Rotation.from_rotvec(data['theta'][ix,1:].reshape(-1,3)).as_matrix().reshape(n,15,3,3)
    time=data['frame'][ix].astype(float)
    targets=np.linspace(time[0],time[-1],N)
    interp=np.stack([Slerp(time,Rotation.from_matrix(local[:,j]))(targets).as_matrix() for j in range(15)],axis=1)
    world=np.broadcast_to(np.eye(3),(N,16,3,3)).copy()
    for j in range(1,16):
        world[:,j]=world[:,P[j]]@interp[:,j-1]
    return interp,world

def decimate(vertices,faces,target):
    """Cluster only the display mesh. Joint transforms and IK stay unchanged."""
    scale=max(float(np.ptp(vertices,axis=0).max()),1e-8)
    for resolution in (96,72,56,48,40,34,28):
        groups=np.floor((vertices-vertices.min(0))/scale*resolution).astype(np.int32)
        _,label=np.unique(groups,axis=0,return_inverse=True)
        remap=label[faces]
        use=(remap[:,0]!=remap[:,1])&(remap[:,1]!=remap[:,2])&(remap[:,0]!=remap[:,2])
        remap=remap[use]
        if len(remap)<max(target//3,300):
            return vertices,faces
        _,index=np.unique(np.sort(remap,axis=1),axis=0,return_index=True)
        remap=remap[np.sort(index)]
        if len(remap)<=target or resolution==28:
            n=len(np.bincount(label))
            counts=np.bincount(label).astype(float)
            xyz=np.stack([np.bincount(label,weights=col,minlength=n)/counts for col in vertices.T],axis=1)
            return xyz,remap
    return vertices,faces

def visual_mesh(hand,path,tree):
    segments=[]
    parts=[]
    cursor=0
    for link in tree.findall('link'):
        for vis in link.findall('visual'):
            m=vis.find('geometry/mesh')
            if m is None: continue
            model=trimesh.load_scene(path.parent/m.get('filename'),process=True).to_geometry()
            vertices=np.array(model.vertices)*vector(m,'scale','1 1 1')
            faces=np.array(model.faces)
            # Reduce dense CAD tessellation while keeping the actual URDF shape.
            if len(faces)>4000:
                vertices,faces=decimate(vertices,faces,3600)
            o=origin(vis.find('origin'))
            transformed=vertices@o[:3,:3].T+o[:3,3]
            normals=trimesh.Trimesh(vertices=transformed,faces=faces,process=False).vertex_normals
            v,n,j=f32(transformed),f32(normals),u32(faces.ravel())
            parts.append(dict(link=link.get('name'),byteOffset=cursor,vertexCount=len(v),indexCount=len(j)))
            cursor+=v.nbytes+n.nbytes+j.nbytes
            segments.extend([v.tobytes(),n.tobytes(),j.tobytes()])
    path_out=OUT/f'{hand}-mesh.bin'
    path_out.write_bytes(b''.join(segments))
    return dict(file=path_out.name,parts=parts,bytes=cursor)

def fit_trained(h,robot,backend,net,rest,observations):
    y=infer(net,observations,np.broadcast_to(rest,observations.shape),'length')@robot.c.T
    qs=[]; limits=0.; errors=[]; ok=0
    for t in y:
        u,q,p,s=backend.solve(t)
        delta=np.max(np.abs(q-backend.A@u-backend.b))
        assert delta<1e-10
        qs.append(q)
        limits=max(limits,s['full_limit_violation_rad'])
        errors.append(np.mean((p-t)**2))
        ok+=int(s['success'])
    assert limits<1e-9 and np.isfinite(qs).all()
    return robot.poses(np.asarray(qs)),dict(frames=len(qs),converged=ok,max_joint_limit_violation_rad=float(limits),
             visualization_tracking_rmse_mm=float(1000*np.sqrt(np.mean(errors))))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=dict(np.load(ARCHIVE/'expansion/data.npz'))
    archive=ARCHIVE/'multi_robot_ik_revalidation_matched_20261030'
    protocol=json.loads((archive/'protocol.json').read_text())
    mean=data['target_rest'][data['target_group']=='train'].mean(0)
    xfreeze=json.loads((ROOT/'experiments/frozen_external_frontend_20261210/freeze.json').read_text())
    fpath=ROOT/'experiments/zero_shot_frontend_20261210/motion_clean.npz'
    assert next(v for k,v in xfreeze['hashes'].items() if Path(k).name==fpath.name)==sha(fpath)
    zd=ZeroShotDecoder(fpath)
    weight=ARCHIVE/'multi_robot_condition_training_20261030/seed7/length_best.npz'
    assert sha(weight)==protocol['weights']['length_7']['sha256']
    net=restore(weight,'length')
    robots={h:RobotMotion(h,protocol) for h in TRAINED}
    robots.update({h:NovelHand(h,xfreeze['targets'][h],mean) for h in EXTERNAL})
    rest={h:np.load(archive/h/'geometry.npz')['custom_rest_m'] for h in TRAINED}
    backends={}
    for h in TRAINED:
        if h=='linker':
            backends[h]=Robot(urdf=robots[h].path)
        else:
            backends[h]=Model(robots[h].path,[{'link':l,'offset':off} for l,off in robots[h].sites])
    md=ManoData()
    hface=u32(md.faces.ravel())
    (OUT/'human-faces.bin').write_bytes(hface.tobytes())
    robot_meta={}
    for h in HANDS:
        robot_meta[h]=dict(label=LABELS[h],group='unseen' if h in EXTERNAL else 'covered',color=COLORS[h],
                           **visual_mesh(h,robots[h].path,robots[h].tree))
    for h in TRAINED:
        # Reproduce archived decoder outputs on the exact input rows first.
        a=robots[h].archive
        subset=np.arange(12)
        source=data['source'][a['source_indices'][subset]]
        t=infer(net,source,np.broadcast_to(rest[h],source.shape),'length')@robots[h].c.T
        np.testing.assert_allclose(t,a['target_robot_m'][subset],atol=1e-9,rtol=0)

    shape_rows=get_shapes(data,md)
    assert all(b[2]>a[2] for a,b in zip(shape_rows,shape_rows[1:]))
    arrays={}
    stats={}
    trace={}
    sequences=[]
    verts=len(md.template)
    for name,subject,sequence,ix in selected_rows(data):
        local,world=samples(data,ix)
        variants={}
        stats[name]={}
        trace[name]={}
        for size,title,width,sid,beta in shape_rows:
            points,mesh=source_mesh(md,beta,local,world)
            assert mesh.shape==(N,verts,3) and np.isfinite(mesh).all()
            out=[f32(mesh).tobytes()]
            offset=len(out[0])
            trace[name][size]={'humanVertexSha256':hashlib.sha256(out[0]).hexdigest()}
            stats[name][size]={}
            for h in HANDS:
                if h in TRAINED:
                    transforms,st=fit_trained(h,robots[h],backends[h],net,rest[h],points)
                else:
                    target=zd.geometry(points,robots[h].rest)
                    transforms,_,st=robots[h].fit(target)
                mats=np.stack([robots[h].to_human@transforms[part['link']] for part in robot_meta[h]['parts']],axis=1)
                assert np.isfinite(mats).all()
                # Three.js consumes column-major matrices.
                motion=f32(mats.swapaxes(-2,-1)).tobytes()
                out.append(motion)
                trace[name][size][h]={'sha256':hashlib.sha256(motion).hexdigest(),'offset':offset}
                offset+=len(motion)
                stats[name][size][h]=st
            file=f'{name.lower()}-{size}.bin'
            (OUT/file).write_bytes(b''.join(out))
            variants[size]=file
            print(name,size,'palm mm',round(width,1),'asset bytes',offset,flush=True)
        sequences.append(dict(id=name,label=MOTION_LABELS[name],variants=variants))
    for name,row in trace.items():
        for metric in ('humanVertexSha256',)+HANDS:
            x=[q[metric] for q in row.values()]
            hashes=[v if isinstance(v,str) else v['sha256'] for v in x]
            assert len(set(hashes))==len(shape_rows),(name,metric)
    basis=frame(mean)
    catalog=dict(fps=FPS,frameCount=N,human={'file':'human-faces.bin','vertexCount':verts,'indexCount':len(hface),
        'color':COLORS['human']},robots=robot_meta,motions=sequences,shapes=[dict(id=s,label=t,palmWidthMm=round(w,1)) for s,t,w,_,_ in shape_rows],
        view={'forward':basis[:,0].tolist(),'side':basis[:,1].tolist(),'normal':basis[:,2].tolist()})
    put(OUT/'catalog.json',catalog)
    put(HERE/'explorer_provenance.json',dict(checkpointSha=sha(weight),zeroShotSha=sha(fpath),
        shapes=[dict(id=s,source_train_subject=sid,palm_width_mm=w,beta=b.tolist()) for s,t,w,sid,b in shape_rows],
        sampled_frames=N,sourceIds={name:data['ids'][ix].tolist() for name,_,_,ix in selected_rows(data)},
        scope='Demonstration based on frozen model inference and bounded IK. Shape variants are MANO reconstructions.',
        outputs=trace,checks=stats))

if __name__=='__main__': main()
