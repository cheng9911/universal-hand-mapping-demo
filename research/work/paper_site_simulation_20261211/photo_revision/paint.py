from pathlib import Path
import json
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET

out=Path(__file__).resolve().parent
old=out.parent/'blender_assets_real'
meta=json.loads((old/'materials.json').read_text())
data=np.load(old/'robot_visuals.npz')
packed={'manoFaces':data['manoFaces']}
refs={
'linker':'https://linkerbot.cn/details/LinkerHandL20/',
'inspire':'https://en.inspire-robots.com/product-category/the-dexterous-hands/',
'ability':'https://www.psyonic.io/ability-hand',
'svh':'https://schunk.com/de/en/gripping-systems/special-gripper/svh/c/PGR_3161',
'xhand':'https://www.robotera.com/upload/goods/20241208/2ab64afaae0098db948e9d4063951c28.pdf',
'wuji':'https://wuji.tech/en/hand'}
def mat(name,color,metal,rough):
 return dict(name=name,srgb=[int(color[i:i+2],16)/255 for i in (0,2,4)],metal=metal,rough=rough)
alloy=mat('L20 satin silver dorsal covers','bcbdb7',.48,.38)
for h,r in meta['models'].items():
 r['appearanceReference']=refs[h]
 new=[]
 if h=='linker':
  tree=ET.parse(r['urdf'])
  rot={'hand_base_link':np.eye(3)}
  joints=tree.findall('joint')
  while any(j.find('child').get('link') not in rot for j in joints):
   for j in joints:
    pa=j.find('parent').get('link')
    if pa in rot:
     rot[j.find('child').get('link')]=rot[pa]@Rotation.from_euler('xyz',np.fromstring(j.find('origin').get('rpy','0 0 0'),sep=' ')).as_matrix()
 for p in r['parts']:
  key=p['key']; link=p['link']; m=p['material']; n=m['name']; v=data[key+'v']; f=data[key+'f']
  if h=='wuji':
   m=(mat('Wuji dark palm housing','262c31',.15,.42) if 'palm' in link else mat('Wuji soft gray finger pads','c1c5c5',.04,.57) if 'fingertip' in n else mat('Wuji satin alloy frame','b9c0c3',.58,.31))
  elif h=='svh':
   if 'Gummi' in n: m=mat('SVH black grip rubber','28292b',.015,.76)
   elif 'goeldlich' in n: m=mat('SVH brass hardware','cba35f',.68,.32)
   elif 'Schwarz' in n: m=mat('SVH black wrist and palm','292b2f',.09,.48)
  elif h=='inspire':
   m=mat('Inspire ivory shell','eeeae2',.08,.37) if 'neutral' in n else mat('Inspire black grip','242326',.02,.66) if 'black' in n else mat('Inspire silver linkage','c5c8ca',.63,.32)
  elif h=='ability':
   m=mat('Ability carbon shell','38393b',.21,.34) if 'palm' in n else mat('Ability charcoal fingers','242427',.03,.64) if 'rubber' in n else mat('Ability exposed metal','8d9293',.55,.36)
  elif h=='xhand':
   m=mat('XHand warm white dorsal shell','f3f1e9',.11,.36) if 'white' in n else mat('XHand graphite palm and pads','252529',.06,.51)
  groups=[('',np.ones(len(f),bool),m)]
  if h=='linker' and 'brushed' not in n:
   # Localize the silver dorsal shell on fused STL links using the rest palm normal.
   x=v@rot[link][0]
   silver=x[f].mean(axis=1)<np.quantile(x,.52)
   groups=[('',~silver,m),('d',silver,alloy)]
  for suffix,keep,material in groups:
   if not keep.any():continue
   sub=f[keep];idx,inv=np.unique(sub,return_inverse=True)
   tag=key+suffix
   packed[tag+'v']=v[idx];packed[tag+'f']=inv.reshape(-1,3).astype(np.int32)
   new.append({**p,'key':tag,'material':material})
 r['parts']=new
meta['referencePages']=refs
(out/'materials.json').write_text(json.dumps(meta,indent=2))
np.savez(out/'robot_visuals.npz',**packed)
