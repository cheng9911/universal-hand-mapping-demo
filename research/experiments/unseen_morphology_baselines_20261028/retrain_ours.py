"""Repeat the preregistered D architecture/training without replacing old files."""
from pathlib import Path
import sys, shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/shared_motion_expansion'))
import train
from common import sha,dump

out=ROOT/'work/unseen_morphology_baselines_20261028/ours_retrain'
out.mkdir(exist_ok=True)
if not (out/'data.npz').exists():
    (out/'data.npz').symlink_to(ROOT/'work/expansion/data.npz')
if not (out/'protocol.json').exists():
    shutil.copy2(ROOT/'work/expansion/protocol.json',out/'protocol.json')
train.OUT=out
for seed in [7,17,27]:
    train.run('D',seed,12000,128,128)
dump(out/'reuse_contract.json',dict(architecture='Unchanged D: 45 bone-direction coordinates plus 15 target lengths; 128,128 hidden; 48 outputs',common_observation='All methods receive the same 21-point observation; this network uses the first16 joint origins only',training='Full12025 frames, equal-subject cycles, multiple train targets; seeds7,17,27; inherited hyperparameters frozen before new comparison',weights={str(p.name):sha(p) for p in (out/'models').glob('*.npz') if not p.stem.endswith('_pairs')},old_files_untouched=True))
