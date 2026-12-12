"""Single-frame official ASRN inference with observation-only preprocessing."""
from s2h_adapter import *
from human_model import fit_observation
from common import sha,dump
from collections import deque
import time,json


class S2HOnline:
    def __init__(self,net,target_beta,data=None):
        self.net=net;self.data=ManoData() if data is None else data
        self.custom=target_beta is None
        if self.custom:
            from s2h_custom import custom_armature
            self.target,self.target_arm,self.offset=custom_armature()
        else:
            self.beta=torch.tensor(target_beta,dtype=torch.float32)[None]
            self.target_arm=make_armature(self.beta)
            self.target=self.data.model(target_beta)
        self.source_arm=make_armature()
        # Match native training's float32 packed input. Axis assets may be
        # float64; leaving them implicit makes Conv1d reject online features.
        self.target_tbs=self.target_arm.m_tbs.float()
        self.history=deque(maxlen=8)

    def reset(self):self.history.clear()

    @torch.no_grad()
    def __call__(self,observed21,score_semantics=True):
        start=time.perf_counter()
        fitted=fit_observation(self.data,observed21)
        enc=encode(self.source_arm,torch.tensor(fitted['beta'],dtype=torch.float32)[None],
                   torch.tensor(fitted['q'],dtype=torch.float32)[None])
        self.history.append(enc);h=list(self.history);h=[h[0]]*(8-len(h))+h
        batch={k:torch.stack([v[k][0] for v in h],dim=-1)[None].float() for k in enc}
        prep=time.perf_counter()-start;start=time.perf_counter()
        raw=self.net.mixamo_forward(batch,self.offset,self.target_tbs) if self.custom else self.net.mano_forward(batch,self.beta[:,:,None].expand(-1,-1,8),self.target_tbs)
        # Convert only the current output. Native TBS conversion is per frame,
        # so discarding past outputs does not change the current prediction.
        quat=matrix_to_quaternion(rotation_6d_to_matrix(raw[:,-1:]))
        self.target_arm.bs_rotations=quat
        if self.custom:
            from s2h_custom import INVERSE
            rotations=self.target_arm.hand_rotations[...,INVERSE,:]
        else:rotations=self.target_arm.hand_rotations[...,self.target_arm.hand_j_ori_in_arm,:]
        q=quaternion_to_axis_angle(rotations[0,0,1:16]).numpy().reshape(45)
        mapping=time.perf_counter()-start;start=time.perf_counter()
        points=self.target.forward(q)[0];post=time.perf_counter()-start
        # Native semantic agreement is evaluation only, outside inference time.
        def similarity(a,b):
            return float((torch.nn.functional.normalize(a,dim=-1)*torch.nn.functional.normalize(b,dim=-1)).sum(-1).mean())
        sr=sp=float('nan')
        if score_semantics:
            rf,rp=self.target_arm.relative_tbs_coordinates()
            sr=similarity(rf[0,0],enc['relative_finger_tbs'][0]);sp=similarity(rp[0,0],enc['relative_palm_tbs'][0])
        finite=bool(np.isfinite(points).all())
        return dict(points=points,q=q,raw_q=q.copy(),raw_6d=raw[0,-1].numpy(),
            status=1 if finite else -1,failed=not finite or not fitted['success'],fallback=False,
            objective=np.nan,nfev=fitted['nfev'],prep_s=prep,map_s=mapping,post_s=post,
            fit_q=fitted['q'],fit_beta=fitted['beta'],fit_success=fitted['success'],fit_rmse_mm=fitted['fit_rmse_mm'],
            semantic_finger_cosine=sr,semantic_palm_cosine=sp,
            native_rf=enc['relative_finger_tbs'][0].numpy(),native_rp=enc['relative_palm_tbs'][0].numpy(),
            native_source_tbs=enc['m_tbs'][0].numpy())


def load_completed(seed,custom=False):
    root=runtime.WORK/f's2h_native_training/seed{seed}'
    audit=json.loads((root/'training_audit.json').read_text())
    assert audit['completed_epochs']==100,'Native training has not completed the frozen budget'
    last=list(root.rglob('last.ckpt'));assert len(last)==1,last
    saved=torch.load(last[0],map_location='cpu')
    paths=[]
    for key,value in saved['callbacks'].items():
        if 'ModelCheckpoint' in key and ('val/mixamo_semi_rf_dir_err' if custom else 'val/mano_semi_rf_dir_err') in key:
            paths.append(Path(value['best_model_path']))
    assert len(paths)==1 and paths[0].exists(),paths
    net=make_network();state=torch.load(paths[0],map_location='cpu');net.load_state_dict(state['state_dict']);net.eval()
    return net,dict(checkpoint=str(paths[0]),sha256=sha(paths[0]),selected_epoch=int(state['epoch']),
                    completed_epochs=audit['completed_epochs'],training_seconds=audit['history'][-1]['elapsed_seconds'])
