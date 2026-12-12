"""Rebind the website's solved trajectories to the material-separated URDF geometry."""
from pathlib import Path
import json
from shutil import copyfile
import numpy as np
import trimesh

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=HERE/'site_before_blender_realcolor/explorer'
DEST=HERE/'photo_revision/explorer'
DEST.mkdir(exist_ok=True)
assets=HERE/'photo_revision'
packed=np.load(assets/'robot_visuals.npz')
mat=json.loads((assets/'materials.json').read_text())['models']
catalog=json.loads((SOURCE/'catalog.json').read_text())
old=catalog['robots']
new={}
indices={}
for h,m in old.items():
    links=[p['link'] for p in m['parts']]
    rep=[]
    geometry=[]
    offsets=0
    groups=[]
    for part in mat[h]['parts']:
        link=part['link']
        assert links.count(link)==1,(h,link,links.count(link))
        rep.append(links.index(link))
        old_id=part['key']
        V=np.ascontiguousarray(packed[old_id+'v'],dtype='<f4')
        F=np.ascontiguousarray(packed[old_id+'f'],dtype='<u4')
        normals=np.ascontiguousarray(trimesh.Trimesh(vertices=V,faces=F,process=False).vertex_normals,dtype='<f4')
        m_new=part['material']
        color='#'+''.join(f'{round(c*255):02x}' for c in m_new['srgb'])
        groups.append(dict(link=link,byteOffset=offsets,vertexCount=len(V),indexCount=F.size,color=color,
                           metalness=m_new['metal'],roughness=m_new['rough']))
        offsets+=V.nbytes+normals.nbytes+F.nbytes
        geometry.extend([V.tobytes(),normals.tobytes(),F.tobytes()])
    (DEST/m['file']).write_bytes(b''.join(geometry))
    new[h]={**m,'parts':groups,'bytes':offsets}
    indices[h]=np.asarray(rep)
    print(h,'Visual parts',len(links),'→',len(groups),'materials',len({p['color'] for p in groups}))
count=catalog['frameCount']
human=catalog['human']
human_length=count*human['vertexCount']*3
copyfile(SOURCE/human['file'],DEST/human['file'])
for mo in catalog['motions']:
    for file in mo['variants'].values():
        tape=np.fromfile(SOURCE/file,dtype='<f4')
        converted=[tape[:human_length].tobytes()]
        offset=human_length
        for h,m in old.items():
            n=len(m['parts'])
            region=tape[offset:offset+count*n*16].reshape(count,n,16)
            offset+=count*n*16
            expanded=np.ascontiguousarray(region[:,indices[h]])
            assert np.array_equal(expanded[:,0],region[:,indices[h][0]])
            converted.append(expanded.tobytes())
        assert offset==len(tape)
        (DEST/file).write_bytes(b''.join(converted))
catalog['robots']=new
(DEST/'catalog.json').write_text(json.dumps(catalog,separators=(',',':'))+'\n')
print('All 15 explorer combinations preserved with new material-based bindings.')
