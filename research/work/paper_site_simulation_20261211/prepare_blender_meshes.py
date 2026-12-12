"""Prepare material-separated robot visual meshes from the original URDF assets."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import trimesh

from solve_blender_rows import data_and_models, TRAINED, EXTERNAL
import explorer_data as ex
from motion import origin, vector, frame, sha
from render_matrix import view_from_palm

HERE=Path(__file__).resolve().parent
DEST=HERE/'blender_assets_real'
DEST.mkdir(exist_ok=True)
ALL=TRAINED+EXTERNAL

def srgb(linear):
    t=np.array(linear,dtype=float)
    return np.where(t<=.0031308,12.92*t,1.055*np.power(np.maximum(t,0),1/2.4)-.055)

def specs(label,rgb,metal=0.,roughness=.45):
    return dict(name=label,srgb=np.clip(rgb,0,1).tolist(),metal=float(metal),rough=float(roughness))

def component_color(hand,link, visual, materials, mesh):
    if hand=='linker':
        # Photograph reference: black covers and fingertips, exposed steel/thumb mount.
        if link=='hand_base_link':
            return specs('L20 graphite palm cover',[.17,.182,.198],.1,.42)
        if 'metacarpals' in link or 'distal' in link or 'middle' in link:
            return specs('L20 black finger shell',[.12,.132,.148],.08,.44)
        return specs('L20 brushed alloy joints',[.66,.68,.71],.76,.32)
    mat=visual.find('material')
    color=None if mat is None else mat.find('color')
    if color is None and mat is not None:
        if mat.get('name') in materials:
            color=materials[mat.get('name')]
    if color is not None:
        vals=vector(color,'rgba','1 1 1 1')[:3]
        if hand=='xhand':
            return specs('XHand white shell' if vals.mean()>.5 else 'XHand black polymer',
                         vals if vals.mean()>.5 else np.maximum(vals,[.12,.123,.134]),.12,.39)
        return specs('Wuji satin metal' if vals.mean()>.59 else 'Wuji gray fingertip',
                     vals,.66 if vals.mean()>.59 else .28,.38)
    native=getattr(mesh.visual,'material',None)
    factor=getattr(native,'baseColorFactor',None)
    if factor is None:
        factor=getattr(native,'diffuse',None)
    if factor is not None:
        vals=np.asarray(factor,dtype=float)[:3]
        if vals.max()>1: vals/=255
        # glTF baseColor factors are linear. Convert them to a stored sRGB swatch.
        rgb=srgb(vals)
        name=getattr(native,'name',None) or 'original mesh'
        metal=getattr(native,'metallicFactor',None)
        rough=getattr(native,'roughnessFactor',None)
        return specs(f'{hand} {name}',np.maximum(rgb,.09),metal if metal is not None else .16,
                     rough if rough is not None else .46)
    return specs(f'{hand} neutral casing',[.70,.71,.72],.32,.46)

def pack():
    _,mean,hands,_,_,_=data_and_models()
    output={}
    arrays={}
    part_id=0
    for h in ALL:
        o=hands[h]
        relpath=o.path.parent
        materials={x.get('name'):x.find('color') for x in o.tree.findall('material')}
        parts=[]
        for l in o.tree.findall('link'):
            link=l.get('name')
            for vis in l.findall('visual'):
                geom=vis.find('geometry/mesh')
                if geom is None: continue
                p=relpath/geom.get('filename')
                if h in ('ability','svh') and p.with_suffix('.glb').exists():
                    p=p.with_suffix('.glb')
                scene=trimesh.load_scene(p,process=True)
                local=origin(vis.find('origin'))
                scale=vector(geom,'scale','1 1 1')
                for node_name in scene.graph.nodes_geometry:
                    placement,g=scene.graph[node_name]
                    mesh=scene.geometry[g]
                    v=np.asarray(mesh.vertices)@placement[:3,:3].T+placement[:3,3]
                    v=v*scale
                    f=np.asarray(mesh.faces)
                    if h!='linker' and len(f)>1900:
                        v,f=ex.decimate(v,f,1850)
                    v=v@local[:3,:3].T+local[:3,3]
                    if not len(f): continue
                    name=f'p{part_id:04}'
                    part_id+=1
                    arrays[name+'v']=np.ascontiguousarray(v,dtype=np.float32)
                    arrays[name+'f']=np.ascontiguousarray(f,dtype=np.int32)
                    color=component_color(h,link,vis,materials,mesh)
                    parts.append(dict(key=name,link=link,material=color,source=p.name))
        assert parts and np.isfinite(o.to_human).all()
        output[h]={'urdf':str(o.path),'urdfSha256':sha(o.path),'alignment':o.to_human.tolist(),
                   'parts':parts}
        print(h,len(parts),sum(len(arrays[x['key']+'f']) for x in parts),
            'polygons and',len({tuple(x['material']['srgb']) for x in parts}),'swatches',flush=True)
    arrays['manoFaces']=np.ascontiguousarray(ex.ManoData().faces,dtype=np.int32)
    np.savez_compressed(DEST/'robot_visuals.npz',**arrays)
    notes={
        'linker':'Paper hardware pose photographs, with graphite shells and exposed metallic parts approximated by URDF link.',
        'inspire':'Original Inspire glTF component materials.',
        'ability':'Matching PSYONIC URDF glTF material versions.',
        'svh':'Matching SCHUNK SVH component-specific glTF materials.',
        'xhand':'Original native URDF black and white shells, cross-checked with RobotEra product drawings.',
        'wuji':'Satin gray value assignments from the robot URDF, using native metal and fingertip swatches.'
    }
    (DEST/'materials.json').write_text(json.dumps(dict(
        camera=view_from_palm(frame(mean)).tolist(),models=output,materialSources=notes,
        referencePages={
            'xhand':'https://docs.cloud.robotera.com/en/manuals/XHAND-1/v4.0/',
            'wuji':'https://wuji.tech/en/hand',
            'ability':'https://www.psyonic.io/ability-hand',
            'svh':'https://schunk.com/sg/en/gripping-systems/special-gripper/svh/c/PGR_3161'
        }),indent=2)+'\n')

if __name__=='__main__': pack()
