"""Frozen-data adapter for the upstream Lightning CLI and unmodified TBSNet.

No network, loss or optimizer implementation lives here. Both native domains
are passed to MixedData.resolve_tensor in the upstream packed tensor layout.
"""
import runtime
import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import Dataset,DataLoader
from pathlib import Path
from s2h_adapter import make_armature
from pytorch3d.transforms import axis_angle_to_quaternion
from common import sha,dump


def sequence_windows(obs,indices,size=8):
    groups={}
    for i in indices:groups.setdefault((int(obs['subject'][i]),str(obs['sequence'][i])),[]).append(int(i))
    windows=[];owners=[]
    for (subject,sequence),ids in sorted(groups.items()):
        ids=sorted(ids,key=lambda i:(int(obs['frame'][i]),str(obs['source_id'][i])))
        # Native stride=4. Append an end window when necessary; short sequences
        # are edge-padded. Every real frame occurs, without crossing sequences.
        starts=list(range(0,max(1,len(ids)-size+1),size//2))
        final=max(0,len(ids)-size)
        if starts[-1]!=final:starts.append(final)
        for start in starts:
            w=ids[start:start+size];w=w+[w[-1]]*(size-len(w))
            windows.append(w);owners.append(subject)
    assert set(np.asarray(windows).ravel())==set(indices.tolist())
    return np.asarray(windows),np.asarray(owners)


def mano_packed():
    path=runtime.WORK/'s2h_native_data/mano_packed.npy'
    if path.exists():return np.load(path,mmap_mode='r')
    z=np.load(runtime.WORK/'s2h_features.npz');fit=np.load(runtime.WORK/'fits21.npz')
    assert np.array_equal(z['source_id'],fit['source_id'])
    q=torch.tensor(fit['q'],dtype=torch.float32).reshape(-1,15,3)
    aa=torch.cat([q.new_zeros(len(q),1,3),q,q.new_zeros(len(q),5,3)],1)
    arm=make_armature();quat=axis_angle_to_quaternion(aa)[:,arm.hand_j_ori_indices].numpy()
    fields=[z['shapes'],z['m_tbs'],quat,z['bs_rotations'],z['relative_finger_tbs'],z['relative_palm_tbs']]
    packed=np.concatenate([v.reshape(len(q),-1) for v in fields],1).astype('float32')
    assert packed.shape==(len(q),2074) and np.isfinite(packed).all()
    path.parent.mkdir(exist_ok=True);np.save(path,packed)
    return packed


class PairedDomains(Dataset):
    def __init__(self,mano,windows,subjects,mixamo,training):
        self.mano=mano;self.windows=windows;self.subjects=subjects;self.mixamo=mixamo;self.training=training
        self.groups=[np.flatnonzero(subjects==s) for s in np.unique(subjects)]
        # For training every epoch covers every human window once; oversample
        # smaller subjects to equalize exposure. All auxiliary windows remain.
        self.schedule=[]
        if training:
            largest=max(map(len,self.groups))
            for k in range(largest):
                for g in self.groups:self.schedule.append(int(g[k%len(g)]))
        else:self.schedule=list(range(len(windows)))
        self.length=max(len(self.schedule),len(mixamo))

    def __len__(self):return self.length

    def __getitem__(self,i):
        wi=self.schedule[i%len(self.schedule)]
        human=np.array(self.mano[self.windows[wi]],copy=True).T
        aux=self.mixamo[i%len(self.mixamo)]
        return [[torch.from_numpy(np.array(aux,copy=True)),0],[torch.from_numpy(human),int(self.subjects[wi])]]


class FrozenMixedDataModule(pl.LightningDataModule):
    def __init__(self,data_path:str,data_augment:bool=False,window_size:int=8,
                 normalization:bool=False,batch_size:int=64,num_workers:int=0):
        super().__init__();self.data_path=Path(data_path);self.batch_size=batch_size;self.num_workers=num_workers
        assert window_size==8 and not normalization and not data_augment

    def setup(self,stage=None):
        obs=dict(np.load(runtime.WORK/'observations21.npz'));mano=mano_packed();report={}
        for split,usage,auxname in [('train','train','mixamo_train_left_windows.npy'),('val','validation','mixamo_val_left_windows.npy')]:
            idx=np.flatnonzero(obs['usage']==usage);windows,subjects=sequence_windows(obs,idx)
            aux=np.load(self.data_path/auxname,mmap_mode='r')
            assert aux.shape[1:]==(2127,8) and np.isfinite(aux).all()
            dataset=PairedDomains(mano,windows,subjects,aux,split=='train')
            setattr(self,split+'_dataset',dataset)
            report[split]=dict(real_frames=len(idx),subjects=np.unique(subjects).tolist(),
                human_windows=len(windows),auxiliary_windows=len(aux),paired_windows_per_epoch=len(dataset),
                source_indices=idx.tolist())
        dump(runtime.WORK/'s2h_native_data/coverage.json',report)

    def train_dataloader(self):
        return DataLoader(self.train_dataset,batch_size=self.batch_size,shuffle=True,num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,batch_size=self.batch_size,shuffle=False,num_workers=self.num_workers)


def cli():
    # Keep the author's CLI class, model, training_step, validation_step and
    # optimizer wiring. Only the frozen data module replaces hard-coded names.
    import run.train_mixhand as native
    native.MixedDataModule=FrozenMixedDataModule
    native.cli_main()


if __name__=='__main__':
    import os
    torch.set_num_threads(int(os.environ.get('S2H_TORCH_THREADS','1')))
    cli()
