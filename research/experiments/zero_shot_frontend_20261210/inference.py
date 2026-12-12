"""Offline front end. Canonical 16-point source and aligned target geometry in metres."""
from experiment import (HERE,MOVING,PALM,dirs,lengths,np,assemble,predict_motion,
                        palm_from_length,select_palm)


class ZeroShotDecoder:
    def __init__(self,weights=None):
        with np.load(weights or HERE/'motion_clean.npz') as z:
            self.model=dict(z)

    def _source(self,x):
        x=np.asarray(x,dtype=float);single=x.ndim==2
        x=x[None] if single else x
        if x.ndim!=3 or x.shape[1:]!=(16,3) or not np.isfinite(x).all() or np.any(lengths(x)<1e-9):
            raise ValueError('expected finite nondegenerate source in canonical metres, (N,16,3) or (16,3)')
        return predict_motion(x,self.model),single

    def geometry(self,source,rest):
        rest=np.asarray(rest,dtype=float)
        if rest.shape!=(16,3) or not np.isfinite(rest).all() or np.any(lengths(rest)<1e-9):
            raise ValueError('expected an aligned nondegenerate target rest skeleton, (16,3)')
        motion,single=self._source(source)
        out=assemble(motion,lengths(rest),dirs(rest)[PALM],dirs(rest)[MOVING]-self.model['template_dirs'])
        return out[0] if single else out

    def length_only(self,source,target_lengths,training_bank):
        # Only previously supported training robots may enter this bank. No query rest is requested.
        L=np.asarray(target_lengths,dtype=float);bank=np.asarray(training_bank,dtype=float)
        if L.shape!=(15,) or not np.isfinite(L).all() or np.any(L<=0):raise ValueError('expected 15 positive target lengths in metres')
        if bank.ndim!=3 or bank.shape[0]<2 or bank.shape[1:]!=(16,3) or not np.isfinite(bank).all() or np.any(lengths(bank)<1e-9):
            raise ValueError('expected two or more aligned training skeletons')
        motion,single=self._source(source);kind,_=select_palm(bank)
        out=assemble(motion,L,palm_from_length(L,bank,kind),np.zeros((10,3)))
        return out[0] if single else out
