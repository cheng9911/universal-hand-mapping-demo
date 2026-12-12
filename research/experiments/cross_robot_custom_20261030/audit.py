from urdf_model import *
import json,hashlib
import os
OUT=ROOT/'work/cross_robot_custom_20261030';SRC=Path(os.environ.get('DEX_URDF_HANDS', ROOT / 'dex-urdf/robots/hands'))
PATHS={'inspire':SRC/'inspire_hand/inspire_hand_left.urdf','ability':SRC/'ability_hand/ability_hand_left.urdf','svh':SRC/'schunk_hand/schunk_svh_hand_left.urdf'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
    result={}
    for name,path in PATHS.items():
        m=Model(path);m.set_sites([dict(link=x,offset=[0,0,0]) for x in m.links]);a=m.audit();a['sha256']=sha(path);a['validation']=m.validate();result[name]=a
        print(name,'declared',len(m.declared_active),'effective',len(m.active),'locked',m.locked,a['validation'])
    (OUT/'urdf_audit.json').write_text(json.dumps(result,indent=2)+'\n')
