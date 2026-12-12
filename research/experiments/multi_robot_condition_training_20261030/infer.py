"""New primary decoder interface: canonical 16 points + target rest skeleton."""
from train_compare import restore, infer, OUT, np
import argparse

def prepare_inputs(source_m, target_rest_m):
    source=np.asarray(source_m,dtype=float)
    single=source.ndim==2
    if single:source=source[None]
    if source.ndim!=3 or source.shape[1:]!=(16,3):raise ValueError('source_m must have shape (16,3) or (N,16,3)')
    target=np.asarray(target_rest_m,dtype=float)
    if target.shape==(16,3):target=np.broadcast_to(target,source.shape)
    if target.shape!=source.shape:raise ValueError('target_rest_m must be (16,3) or match source shape')
    if not np.isfinite(source).all() or not np.isfinite(target).all():raise ValueError('Inputs must be finite metre coordinates')
    return source,target,single

class GeometryDecoder:
    """Load weights once, then map successive canonical observations."""
    def __init__(self,model_path=None):
        self.net=restore(model_path or OUT/'seed7/geometry_best.npz','geometry')

    def predict(self,source_m,target_rest_m):
        source,target,single=prepare_inputs(source_m,target_rest_m)
        # No fitting, target-answer access or robot IK happens here.
        y=infer(self.net,source,target,'geometry')
        return y[0] if single else y

def map_motion(source_m, target_rest_m, model_path=None):
    """One-off convenience API; reuse GeometryDecoder for sequential inference."""
    return GeometryDecoder(model_path).predict(source_m,target_rest_m)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);ap.add_argument('--model')
    a=ap.parse_args();x=np.load(a.input)
    from pathlib import Path
    if Path(a.output).exists():raise RuntimeError('Refusing to overwrite inference output')
    np.savez_compressed(a.output,prediction_m=map_motion(x['source_m'],x['target_rest_m'],a.model))
