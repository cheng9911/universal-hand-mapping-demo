"""Execution/provenance callbacks, no modification to the native objective."""
import runtime
import sys,time,json,platform
sys.path.insert(0,str(runtime.ROOT/'experiments/shared_motion_expansion'))
import torch
import pytorch_lightning as pl
from common import dump,sha


class TrainingAudit(pl.Callback):
    def on_train_start(self,trainer,pl_module):
        self.start=time.perf_counter();self.rows=[]
        self.parameters=sum(p.numel() for p in pl_module.parameters())
        self.seen_batches=0

    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        self.seen_batches+=1

    def on_train_epoch_end(self,trainer,pl_module):
        values={k:float(v.detach()) for k,v in trainer.callback_metrics.items() if hasattr(v,'detach') and v.numel()==1}
        if not all(torch.isfinite(torch.tensor(v)) for v in values.values()):raise RuntimeError('Nonfinite native training/validation metric')
        row=dict(epoch=trainer.current_epoch,global_step=trainer.global_step,batches=self.seen_batches,
                 elapsed_seconds=time.perf_counter()-self.start,metrics=values)
        self.rows.append(row)
        dump(runtime.Path(trainer.default_root_dir)/'training_audit.json',dict(parameters=self.parameters,
            completed_epochs=len(self.rows),history=self.rows,torch=torch.__version__,threads=torch.get_num_threads(),
            note='Native TBSNet has two optimizers; global_step counts optimizer steps. Each paired batch presents both domains.'))
        print('NATIVE_S2H epoch',trainer.current_epoch,'steps',trainer.global_step,
              'elapsed_s',round(row['elapsed_seconds'],1),'val_mano_semi_rf',values.get('val/mano_semi_rf_dir_err'),flush=True)


def create_configs():
    import yaml,copy
    w=runtime.WORK;up=w/'upstream/Semantics2Hands';base=yaml.safe_load((up/'config/ASRN.yaml').read_text())
    cdir=w/'s2h_configs';cdir.mkdir(exist_ok=True)
    for seed in [7,17,27]:
        cfg=copy.deepcopy(base);cfg['seed_everything']=seed
        cfg['model'].update(smplx_model_path=str(w/'assets/models'),mano_axis_path=str(w/'assets/mano_finger_axis.pkl'),is_rhand=False)
        cfg['data'].update(data_path=str(w/'s2h_native_data'),num_workers=0)
        cfg['trainer'].update(accelerator='cpu',devices=1,enable_progress_bar=False,
            default_root_dir=str(w/f's2h_native_training/seed{seed}'),deterministic=True,
            logger={'class_path':'pytorch_lightning.loggers.CSVLogger','init_args':{'save_dir':str(w/f's2h_native_training/seed{seed}'),'name':'native_logs'}})
        cfg['trainer']['callbacks']=cfg['trainer']['callbacks'][:2]+[{'class_path':'s2h_training_control.TrainingAudit'}]
        cfg['trainer']['callbacks'][0]['init_args']['save_last']=True
        (cdir/f'seed{seed}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    dump(cdir/'config_provenance.json',dict(native_config_sha256=sha(up/'config/ASRN.yaml'),
        method='Official ASRN/TBSNet, unmodified native training_step/validation_step/configure_optimizers and LightningCLI',
        data_adapter='FrozenMixedDataModule replaces only hard-coded actor/split list, gives original packed domain tensors',
        changes=['left-hand geometry and exact reflection of official auxiliary right-hand observations',
                 'approved auxiliary train roles Aj/BigVegas/Kaya; auxiliary validation SportyGranny',
                 'frozen21-subject training and subject9 validation; subject-balanced padded sequence windows cover all human frames',
                 'CPU runtime; CSV logging; three fixed seeds; retain both native best checkpoints and last instead of every fifth epoch'],
        original_settings_retained=['100 epochs','batch64','8-frame windows','Adam1e-4','gradient norm clip0.5','all native architecture/loss/weights'],
        model_selection='Native val/mano_semi_rf_dir_err for MANO; val/mixamo_semi_rf_dir_err for skeletal head',
        config_sha256={p.name:sha(p) for p in cdir.glob('seed*.yaml')}))


if __name__=='__main__':create_configs()
