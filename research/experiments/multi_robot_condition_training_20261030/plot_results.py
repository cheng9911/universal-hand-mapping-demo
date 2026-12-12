"""Visualize all seed histories and the verified final comparison."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULT=Path(__file__).parent/'results'
if json.loads((RESULT/'verification.json').read_text())['status']!='passed':raise RuntimeError('Verification required')
a=json.loads((RESULT/'aggregate.json').read_text());fig,ax=plt.subplots(1,2,figsize=(12,4.5))
colors={'length':'#0072B2','geometry':'#D55E00'}
for mode in colors:
    vals=[]
    for seed in [7,17,27]:
        h=json.loads((RESULT/f'seed{seed}_history.json').read_text());x=np.array([r['step'] for r in h]);vals.append([r[mode]['weighted_rmse_mm'] for r in h])
    vals=np.array(vals);ax[0].plot(x,vals.mean(0),color=colors[mode],label=mode)
    ax[0].fill_between(x,vals.min(0),vals.max(0),color=colors[mode],alpha=.14)
ax[0].set(xlabel='Training updates',ylabel='Validation weighted RMSE (mm)',title='Mean and range across three seeds',yscale='log')
ax[0].legend(frameon=False);ax[0].grid(alpha=.2)
targets=list(a);x=np.arange(len(targets));width=.34
for mode,shift in [('length',-width/2),('geometry',width/2)]:
    mean=[a[t][mode]['rmse_mm_mean'] for t in targets];sd=[a[t][mode]['rmse_mm_seed_std_ddof1'] for t in targets]
    ax[1].bar(x+shift,mean,width,color=colors[mode],label=mode,yerr=sd,capsize=3,alpha=.8)
    for k,seed in enumerate([7,17,27]):ax[1].scatter(x+shift+(k-1)*.04,[a[t][mode]['per_seed_rmse_mm'][str(seed)] for t in targets],s=12,color='black',zorder=4)
ax[1].set_xticks(x);ax[1].set_xticklabels(['Human','Old Custom','Inspire','Ability','SVH'])
ax[1].set(ylabel='Test coordinate RMSE (mm)',title='Unseen human sources; known robot targets');ax[1].legend(frameon=False)
for axis in ax:axis.spines[['top','right']].set_visible(False)
fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(RESULT/f'training_comparison.{ext}',dpi=180,bbox_inches='tight')
