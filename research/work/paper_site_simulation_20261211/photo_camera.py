"""Fit one static center per URDF and one shared orthographic scale for both views."""
import itertools
import json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent/'photo_revision/explorer'
catalog=json.loads((OUT/'catalog.json').read_text())
poses=[np.fromfile(OUT/filename,dtype='<f4') for motion in catalog['motions'] for filename in motion['variants'].values()]
count=catalog['frameCount']
n=catalog['human']['vertexCount']
offset=count*n*3
robot_bounds={}
robot_bounds['human']=np.concatenate([v[:offset].reshape(-1,3) for v in poses])
for key,meta in catalog['robots'].items():
    data=(OUT/meta['file']).read_bytes()
    part_count=len(meta['parts'])
    length=count*part_count*16
    transforms=np.concatenate([v[offset:offset+length].reshape(count,part_count,4,4).swapaxes(-2,-1) for v in poses])
    corners=[]
    for i,p in enumerate(meta['parts']):
        v=np.frombuffer(data,dtype='<f4',count=p['vertexCount']*3,offset=p['byteOffset']).reshape(-1,3)
        xyz=np.array(list(itertools.product(*zip(v.min(0),v.max(0)))))
        t=transforms[:,i]
        corners.append((xyz@t[:,:3,:3].transpose(0,2,1)+t[:,None,:3,3]).reshape(-1,3))
    robot_bounds[key]=np.concatenate(corners)
    offset+=length
    assert offset<=len(poses[0])
assert offset==len(poses[0])
forward,side,normal=(np.array(catalog['view'][k]) for k in ('forward','side','normal'))
camera_dirs=[]
for factor in (.28,1.65):
    direction=-normal+factor*side-.19*forward
    right=np.cross(forward,direction);right/=np.linalg.norm(right)
    up=np.cross(direction,right);up/=np.linalg.norm(up)
    camera_dirs.extend([right,up])
max_span=0
centers={}
for k,corners in robot_bounds.items():
    # Preserve a single framing transform when motions or source shape change.
    center=(corners.min(0)+corners.max(0))*.5
    span=np.max(np.abs((corners-center) @ np.array(camera_dirs).T))
    print(k,np.round(center,4),round(float(span),4))
    max_span=max(max_span,float(span))
    centers[k]=center.tolist()
catalog['view']['centers']=centers
catalog['view']['halfSpan']=round(max_span*1.11,5)
(OUT/'catalog.json').write_text(json.dumps(catalog,separators=(',',':'))+'\n')
print('Orthographic half-span',catalog['view']['halfSpan'])
