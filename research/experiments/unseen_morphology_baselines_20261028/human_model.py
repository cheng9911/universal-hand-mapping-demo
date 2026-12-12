"""MANO FK and exact LBS fingertip vertices, with analytic derivatives.

Online fit accepts only observed points. It never accepts the reference pose.
Vertex indices follow Semantics2Hands MANOArmature.mano_vertex_ids (pinned code).
Joint origins remain the audited kinematic FK, not a posed-mesh re-regression.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/shared_motion_expansion'))
from common import P, load_corrected, ManoUnpickler

TIPS = np.array([333, 444, 672, 555, 744])
TIP_PARENTS = np.array([3, 6, 9, 12, 15])
MCP = np.array([1, 4, 7, 10, 13])


def skew(v):
    out = np.zeros(np.shape(v)[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


class ManoData:
    def __init__(self):
        m = load_corrected()
        with (ROOT / 'mano_v1_2/models/MANO_LEFT.pkl').open('rb') as f:
            raw = ManoUnpickler(f, encoding='latin1').load()
        self.template = m['v_template']
        self.shape_dirs = m['shapedirs']
        self.jreg = m['jreg'].toarray() if hasattr(m['jreg'], 'toarray') else m['jreg']
        self.pose_dirs = np.asarray(raw['posedirs'])
        self.weights = np.asarray(raw['weights'])
        self.faces = np.asarray(raw['f'])
        self.rest_template = self.jreg @ self.template
        self.rest_dirs = np.einsum('jv,vck->jck', self.jreg, self.shape_dirs)
        self.shape_design = (self.rest_dirs[MCP] - self.rest_dirs[0]).reshape(15, 10)
        self.shape_inverse = np.linalg.pinv(self.shape_design)

    def infer_shape(self, observed21):
        # MCP origins are children of the fixed wrist. Their canonical positions
        # depend on shape but not finger articulation. No annotation beta is read.
        canonical = observed21 - observed21[0]
        y = canonical[MCP] - (self.rest_template[MCP] - self.rest_template[0])
        return self.shape_inverse @ y.reshape(-1)

    def model(self, beta):
        v = self.template + np.einsum('vck,k->vc', self.shape_dirs, beta)
        j = self.jreg @ v
        return HumanModel(j-j[:1], v[TIPS]-j[:1], self.pose_dirs[TIPS], self.weights[TIPS])


class HumanModel:
    def __init__(self, rest, tips, pose_dirs, weights):
        self.rest = np.asarray(rest)
        self.tips = np.asarray(tips)
        self.pose_dirs = np.asarray(pose_dirs)
        self.weights = np.asarray(weights)

    def forward(self, q, jac=False):
        q = np.asarray(q).reshape(15, 3)
        local = Rotation.from_rotvec(q).as_matrix()
        world = np.zeros((16, 3, 3)); world[0] = np.eye(3)
        points = np.zeros((16, 3))
        if jac:
            a = np.linalg.norm(q, axis=-1)
            k = skew(q)
            b = np.empty(15); c = np.empty(15)
            small = a < 1e-5
            b[small] = .5 - a[small]**2/24
            c[small] = 1/6 - a[small]**2/120
            b[~small] = (1-np.cos(a[~small]))/a[~small]**2
            c[~small] = (a[~small]-np.sin(a[~small]))/a[~small]**3
            right = np.eye(3)-b[:, None, None]*k+c[:, None, None]*(k@k)
            # [joint, derivative coordinate, row, column]
            dl = local[:, None] @ skew(np.swapaxes(right, -1, -2))
            dw = np.zeros((16, 45, 3, 3)); dp = np.zeros((16, 45, 3))
            dlocal = np.zeros((15, 3, 3, 45))
            for j in range(15):
                dlocal[j, :, :, 3*j:3*j+3] = dl[j].transpose(1, 2, 0)
        for j in range(1, 16):
            p = P[j]; edge = self.rest[j]-self.rest[p]
            points[j] = points[p] + world[p] @ edge
            world[j] = world[p] @ local[j-1]
            if jac:
                dp[j] = dp[p] + dw[p] @ edge
                dw[j] = dw[p] @ local[j-1]
                dw[j, 3*(j-1):3*j] += world[p][None] @ dl[j-1]
        feature = (local-np.eye(3)).reshape(135)
        vposed = self.tips + np.einsum('vck,k->vc', self.pose_dirs, feature)
        relative = vposed[:, None, :] - self.rest[None, :, :]
        vt = np.einsum('vj,jab,vjb->va', self.weights, world, relative) + self.weights @ points
        output = np.concatenate([points, vt])
        if not jac:
            return output, world
        dvp = np.einsum('vck,ki->vic', self.pose_dirs, dlocal.reshape(135, 45))
        dvt = (np.einsum('vj,jkab,vjb->vka', self.weights, dw, relative)
               + np.einsum('vj,jab,vkb->vka', self.weights, world, dvp)
               + np.einsum('vj,jka->vka', self.weights, dp))
        return output, world, np.concatenate([dp, dvt]).transpose(0, 2, 1), dw

    def minimum_twist_initial(self, observation):
        q = np.zeros((15, 3)); world = [np.eye(3) for _ in range(16)]
        # Choose a minimum-angle rotation for each outgoing observed bone.
        # This is an initializer only. The exact LBS fit below refines all angles.
        for j in range(1, 16):
            child = j+1 if j % 3 else 16+list(TIP_PARENTS).index(j)
            rest_child = self.rest[child] if child < 16 else self.tips[child-16]
            a = rest_child-self.rest[j]
            b = world[P[j]].T @ (observation[child]-observation[j])
            a /= max(np.linalg.norm(a), 1e-12); b /= max(np.linalg.norm(b), 1e-12)
            cross = np.cross(a, b); dot = np.clip(a@b, -1, 1)
            if dot < -1+1e-8:
                axis = np.cross(a, np.eye(3)[np.argmin(abs(a))]); axis /= np.linalg.norm(axis)
                r = Rotation.from_rotvec(np.pi*axis)
            else:
                r = Rotation.from_matrix(np.eye(3)+skew(cross)+skew(cross)@skew(cross)/max(1+dot, 1e-12))
            q[j-1] = r.as_rotvec(); world[j] = world[P[j]] @ r.as_matrix()
        return q.reshape(-1)


def fit_observation(data, observed21, max_nfev=40, prior_weight=1e-3):
    beta = data.infer_shape(observed21)
    model = data.model(beta)
    obs = observed21-observed21[:1]
    initial = model.minimum_twist_initial(obs)
    cache = {}
    def evaluate(q):
        if 'q' not in cache or not np.array_equal(q, cache['q']):
            pred, world, j, _ = model.forward(q, jac=True)
            cache.update(q=q.copy(), pred=pred, world=world, residual=np.r_[(pred-obs).reshape(-1)*1000, prior_weight*(q-initial)], jac=np.vstack([j.reshape(63,45)*1000, prior_weight*np.eye(45)]))
        return cache
    result = least_squares(lambda q: evaluate(q)['residual'], initial, jac=lambda q: evaluate(q)['jac'], max_nfev=max_nfev, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    final = evaluate(result.x)
    return dict(beta=beta, q=result.x, fitted21=final['pred'], world=final['world'], status=int(result.status), nfev=int(result.nfev), success=bool(result.success), fit_rmse_mm=float(np.sqrt(np.mean(((final['pred']-obs)*1000)**2))))
