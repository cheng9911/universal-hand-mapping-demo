"""Verified aggregate and paired-frame plots; never pick a favorable seed/frame."""
from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
ROOT=Path(__file__).resolve().parents[2];RESULT=Path(__file__).parent/'results';OUT=ROOT/'work/multi_robot_ik_revalidation_matched_20261030'
assert json.loads((RESULT/'verification.json').read_text())['status']=='passed'
a=json.loads((RESULT/'aggregate.json').read_text());hands=list(a);modes=['legacy','length','geometry'];colors=['#777777','#0072B2','#D55E00']
fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(4)
for ax,metric,title in zip(axes,['human','end_to_end'],['Human-to-Custom error','Robot end-to-end error']):
    for k,(mode,col) in enumerate(zip(modes,colors)):
        means=[a[h][mode][metric]['mean_mm'] for h in hands];sd=[a[h][mode][metric]['seed_std_mm'] for h in hands]
        ax.bar(x+(k-1)*.24,means,.23,color=col,yerr=sd,capsize=3,label=mode)
    if metric=='end_to_end':ax.scatter(x,[a[h]['reference_end_to_end_mm'] for h in hands],marker='_',s=240,color='#009E73',label='Reference Custom -> IK',zorder=5)
    ax.set_xticks(x);ax.set_xticklabels(hands);ax.set_ylabel('Coordinate RMSE (mm)');ax.set_title(title);ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(RESULT/f'chain_comparison.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
# Same source frame for all four robots and all three methods; seed7 fixed in advance.
scores=[]
for h in hands:
    per=[]
    for seed in [7,17,27]:
        z=np.load(OUT/h/f'geometry_{seed}.npz');per.append(np.linalg.norm(z['prediction_robot_m']-z['reference_robot_m'],axis=-1).mean(1))
    scores.append(np.mean(per,axis=0))
rank=np.argsort(np.mean(scores,axis=0));parents=np.array([0,0,1,2,0,4,5,0,7,8,0,10,11,0,13,14])
for label,row in [('median',int(rank[len(rank)//2])),('worst',int(rank[-1]))]:
    panels=[];allpts=[];sid=None
    for h in hands:
        C=np.load(OUT/h/'geometry.npz')['human_to_robot'];oracle=np.load(OUT/h/'reference.npz')['prediction_robot_m'][row]@C
        for mode in modes:
            z=np.load(OUT/h/f'{mode}_7.npz');ref=z['reference_robot_m'][row]@C;pred=z['prediction_robot_m'][row]@C;sid=str(z['source_ids'][row])
            panels.append((h,mode,ref*1000,pred*1000,oracle*1000));allpts.extend([ref*1000,pred*1000,oracle*1000])
    points=np.concatenate(allpts);low=points.min(0);high=points.max(0);mid=(low+high)/2;radius=max(high-low)*.55
    fig=plt.figure(figsize=(14,16));fig.suptitle(f'Same source: {sid} | seed7 | {label} aggregate new-route frame',fontsize=13)
    for i,(h,mode,ref,pred,oracle) in enumerate(panels):
        ax=fig.add_subplot(4,3,i+1,projection='3d')
        for xyz,col,style,name in [(ref,'#333333','-','Custom reference'),(oracle,'#009E73',':','Reference -> IK'),(pred,'#D55E00','--','Method -> IK')]:
            for j in range(1,16):ax.plot(*xyz[[parents[j],j]].T,color=col,linestyle=style,linewidth=1.2,label=name if j==1 else None)
        ax.set_title(f'{h} | {mode}',fontsize=10);ax.set(xlim=(mid[0]-radius,mid[0]+radius),ylim=(mid[1]-radius,mid[1]+radius),zlim=(mid[2]-radius,mid[2]+radius))
        ax.set_box_aspect([1,1,1]);ax.view_init(elev=24,azim=-60)
        for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(MaxNLocator(3))
        ax.set_xlabel('X mm',fontsize=8);ax.set_ylabel('Y mm',fontsize=8);ax.set_zlabel('Z mm',fontsize=8)
        if i==0:ax.legend(fontsize=7,loc='upper left')
    fig.subplots_adjust(top=.94,hspace=.16,wspace=.05)
    for ext in ['png','pdf']:fig.savefig(RESULT/f'same_frame_{label}.{ext}',dpi=150,bbox_inches='tight')
    plt.close(fig)
