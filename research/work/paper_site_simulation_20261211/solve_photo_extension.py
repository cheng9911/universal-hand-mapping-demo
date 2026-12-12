from concurrent.futures import ProcessPoolExecutor
import numpy as np
import solve_blender_rows as base

names=['test/Capture0/ROM03_LT_No_Occlusion','test/Capture1/ROM08_Lt_Finger_Occlusions','test/Capture5/0279_knucklecrack','test/Capture6/0389_dh_nontouchROM','test/Capture7/0287_pointingtowardsfeatures']
d=np.load(base.ex.ARCHIVE/'expansion/data.npz')
seq,usage,frames=d['sequence'],d['usage'],d['frame']
base.STORE=base.HERE/'photo_revision'/'extra_poses'
base.STORE.mkdir(exist_ok=True)
for label,name in zip('ABCDE',names):
    ids=np.sort(frames[(seq==name)&(usage=='test_unseen')])
    start=max(0,(len(ids)-90)//2)
    clip=ids[start:start+90]
    base.PREVIEW_WINDOWS[label]=(name,int(clip[0]),int(clip[-1]))
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(base.solve_row,range(5)))
