"""Blender batch scene for the material-accurate, five-row retargeting comparison."""
from pathlib import Path
import json
import math
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

HERE=Path(__file__).resolve().parent
ASSETS=HERE/'photo_revision'
BACK='dorsal' in sys.argv
POSES=ASSETS/'extra_poses' if BACK else HERE/'blender_poses_long'
WIDTH=2560
HEIGHT=1752
ROW_START=271
ROW_GAP=20
H=254
COL0=78
MANO_W=409
W=315
GAP=15
PCT=75
FRAME_RATE=16
FRAME_COUNT=192
ALL=('linker','inspire','ability','svh','xhand','wuji')

def linear(srgb):
    return tuple(x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in srgb)

def material(info,cache):
    key=(tuple(info['srgb']),info['metal'],info['rough'])
    if key in cache:
        return cache[key]
    m=bpy.data.materials.new(info['name'])
    c=(*linear(info['srgb']),1.)
    m.diffuse_color=c
    m.metallic=info['metal']
    m.roughness=info['rough']
    m.use_nodes=True
    bsdf=next(node for node in m.node_tree.nodes if node.type=='BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value=c
    bsdf.inputs['Metallic'].default_value=info['metal']
    bsdf.inputs['Roughness'].default_value=info['rough']
    cache[key]=m
    return m

def mesh(name,verts,faces,mat):
    item=bpy.data.meshes.new(name)
    item.from_pydata(verts.tolist(),[],faces.tolist())
    item.update()
    item.polygons.foreach_set('use_smooth',np.ones(len(item.polygons),dtype=bool))
    item.materials.append(mat)
    return item

def new_collection(name):
    c=bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c

def corners(v):
    lo,hi=v.min(0),v.max(0)
    return np.stack(np.meshgrid(*zip(lo,hi))).T.reshape(-1,3)

def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.render.engine='BLENDER_WORKBENCH'
    s.render.resolution_x=WIDTH
    s.render.resolution_y=HEIGHT
    s.render.resolution_percentage=PCT
    s.render.fps=FRAME_RATE
    s.frame_start=1
    s.frame_end=FRAME_COUNT
    s.render.film_transparent=True
    s.render.image_settings.file_format='PNG'
    s.render.image_settings.color_mode='RGBA'
    s.render.image_settings.compression=1
    s.view_settings.view_transform='Standard'
    s.display.render_aa='FXAA'
    shading=s.display.shading
    shading.light='STUDIO'
    studio={l.name for l in bpy.context.preferences.studio_lights if l.type=='STUDIO'}
    if 'paint.sl' in studio:
        shading.studio_light='paint.sl'
    shading.color_type='MATERIAL'
    shading.show_specular_highlight=True
    shading.show_shadows=False
    shading.show_cavity=True
    shading.cavity_type='SCREEN'
    shading.cavity_ridge_factor=.6
    shading.cavity_valley_factor=.55
    shading.curvature_ridge_factor=.39
    shading.curvature_valley_factor=.45
    shading.show_object_outline=False
    camera=bpy.data.cameras.new('Orthographic comparison camera')
    camera.type='ORTHO'
    camera.ortho_scale=WIDTH
    camera.clip_end=8000
    camera_obj=bpy.data.objects.new('Comparison camera',camera)
    s.collection.objects.link(camera_obj)
    camera_obj.location=(0,0,2000)
    s.camera=camera_obj
    return s

def build():
    s=scene()
    conf=json.loads((ASSETS/'materials.json').read_text())
    data=np.load(ASSETS/'robot_visuals.npz')
    V=np.array(conf['camera'])
    if BACK:
        a=math.radians(147)
        V=np.array([[math.cos(a),0,math.sin(a)],[0,1,0],[-math.sin(a),0,math.cos(a)]])@V
    all_poses=[dict(np.load(POSES/f'{label}.npz')) for label in 'ABCDE']
    world_rotation={h:V@np.array(conf['models'][h]['alignment'])[:3,:3] for h in ALL}
    palette={}
    models={}
    extents={}
    for h in ALL:
        info=conf['models'][h]
        swatches={}
        parts=[]
        lo=np.full(3,np.inf); hi=-lo
        for p in info['parts']:
            n=p['key']
            vert=data[n+'v']
            faces=data[n+'f']
            mat=material(p['material'],palette)
            geo=mesh(f'{h}:{p["link"]}:{n}',vert,faces,mat)
            link=p['link']
            C=corners(vert)
            for poses in all_poses:
                t=poses[h+'__'+link]
                local=t[:,:3,:3]@C.T+t[:,:3,3,None]
                view=(world_rotation[h]@local).transpose(0,2,1)
                lo=np.minimum(lo,view.min((0,1)));hi=np.maximum(hi,view.max((0,1)))
            parts.append((link,geo))
        models[h]=parts
        extents[h]=(lo,hi)
    hp=np.concatenate([u['vertices'] for u in all_poses])@V.T
    extents['mano']=(hp.min((0,1)),hp.max((0,1)))
    faces=np.asarray(data['manoFaces'])
    spans=[max((hi-lo)[1],H/W*(hi-lo)[0]) for lo,hi in extents.values()]
    pixels=.89*H/max(spans)
    centers={k:(lo+hi)/2 for k,(lo,hi) in extents.items()}
    print('Material swatches',len(palette),'Pixels per meter',pixels,flush=True)
    mesh_jobs=[]
    skin_jobs=[]
    skin=material(dict(name='MANO matte skin preview',srgb=[.69,.43,.32],metal=0.,rough=.58),palette)
    for i,label in enumerate('ABCDE'):
        col=new_collection(f'{label} source and six hands')
        y=HEIGHT/2-(ROW_START+i*(H+ROW_GAP)+H/2)
        xb=[COL0+MANO_W/2]+[COL0+MANO_W+GAP+j*(W+GAP)+(18 if j>=4 else 0)+W/2 for j in range(6)]
        vertices=all_poses[i]['vertices']
        mview=(vertices@V.T-centers['mano'])*pixels+np.array([xb[0]-WIDTH/2,y+8,0])
        g=mesh(f'{label} MANO',mview[0],faces,skin)
        obj=bpy.data.objects.new(f'{label} MANO',g)
        col.objects.link(obj)
        skin_jobs.append((g,np.ascontiguousarray(mview,dtype=np.float32)))
        for j,h in enumerate(ALL,1):
            lv=world_rotation[h]
            shift=np.array([xb[j]-WIDTH/2,y,0])
            local={}
            for link,geo in models[h]:
                if link not in local:
                    t=all_poses[i][h+'__'+link]
                    mats=np.broadcast_to(np.eye(4),t.shape).copy()
                    mats[:,:3,:3]=lv@t[:,:3,:3]*pixels
                    mats[:,:3,3]=(t[:,:3,3]@lv.T-centers[h])*pixels+shift
                    local[link]=mats
                ob=bpy.data.objects.new(f'{label} {h} {link}',geo)
                col.objects.link(ob)
                mesh_jobs.append((ob,local[link]))
    def update(scene,depsgraph=None):
        i=max(0,min(FRAME_COUNT-1,scene.frame_current-1))
        for g,vertices in skin_jobs:
            g.vertices.foreach_set('co',vertices[i].ravel())
            g.update()
        for ob,matrices in mesh_jobs:
            ob.matrix_world=Matrix(matrices[i])
        if i%16==0:
            print('Blender pose',i+1,flush=True)
    bpy.app.handlers.frame_change_pre.append(update)
    update(s)
    return s

def main():
    cmd=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    stage=cmd[0] if cmd else 'preview'
    s=build()
    if stage=='preview':
        for i in [36,94,156]:
            s.frame_set(i)
            s.render.filepath=str(HERE/f'realcolor-preview-{i:03}.png')
            start=time.monotonic()
            bpy.ops.render.render(write_still=True)
            print('Preview',i,'elapsed',round(time.monotonic()-start,2),flush=True)
    else:
        dest=ASSETS/('dorsal' if BACK else 'palmar')
        dest.mkdir(exist_ok=True)
        s.render.filepath=str(dest)+'/'
        bpy.ops.render.render(animation=True)

main()
