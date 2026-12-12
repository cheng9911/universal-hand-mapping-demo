from pathlib import Path
import json
import numpy as np
from PIL import Image
p=Path(__file__).resolve().parent
for i,mode in enumerate(('palmar','dorsal')):
 files=sorted((p/mode).glob('*.png'));assert len(files)==192
 samples=np.stack([np.asarray(Image.open(f).resize((960,657))) for f in files[::12]])
 for row in range(5):
  y=round((271+row*274)*.375)
  for col in range(7):
   x=round((78 if col==0 else 78+409+15+(col-1)*330+(18 if col>4 else 0))*.375)
   width=round((409 if col==0 else 315)*.375)
   cropped=samples[:,y:y+95,x:x+width]
   assert (np.ptp(cropped,axis=0).max(-1)>18).mean()>.006,(row,col,mode)
for n in 'ABCDE':
 a,b=[json.loads((d/(n+'.json')).read_text()) for d in (p.parent/'blender_poses_long',p/'extra_poses')]
 assert a['motion_source_subject']==b['motion_source_subject'] and a['beta']==b['beta'] and a['motion_sequence']!=b['motion_sequence']
 for r in b['robots'].values():assert r.get('limit_violation_rad',r.get('max_joint_limit_violation_rad',1))<1e-8
print('Verified both sets of 35 animated panels, five new source sequences, shape identity and new joint limits.')
