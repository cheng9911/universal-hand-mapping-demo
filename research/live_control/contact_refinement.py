"""Bounded model-tip correction; preserves original URDF coupling and limits."""
import numpy as np
from scipy.optimize import least_squares
from .fingertips import FINGERS


def refine_contact(robot, u, distal, lo=None, hi=None, max_step=None):
    info = {'applied': False}
    if distal is None or distal.thumb_angle_mode != 'joint':
        return u, info
    gates = distal.pair_gates
    order = np.argsort(gates)
    k = int(order[-1])
    # Ambiguous multi-finger observations must not switch between conflicting
    # closure tasks. Retain their original continuous soft constraints.
    if gates[k] < .85 or gates[k] - gates[order[-2]] < .2 or np.linalg.norm(distal.gap_vectors_m[k]) > .01:
        return u, info
    points = distal.geometry.forward(u)[0]
    error = float(np.linalg.norm(points[16+k]-points[20]-distal.gap_vectors_m[k]))
    info.update(finger=FINGERS[k], error_before_m=error, error_after_m=error)
    if error <= .001:
        return u, info
    indices = np.array([i for i, name in enumerate(robot.active)
                        if name.startswith(('thumb_', FINGERS[k]+'_'))])
    lower = (robot.lo if lo is None else lo).copy()
    upper = (robot.hi if hi is None else hi).copy()
    if max_step is not None:
        lower = np.maximum(lower, u-max_step)
        upper = np.minimum(upper, u+max_step)
    def expand(x):
        pose = u.copy()
        pose[indices] = x
        return pose
    def objective(x):
        p, _, jac = distal.geometry.forward(expand(x), True)
        residual = np.r_[p[16+k]-p[20]-distal.gap_vectors_m[k], .0005*(x-u[indices])]
        derivative = np.r_[(jac[16+k]-jac[20])[:,indices], .0005*np.eye(len(indices))]
        return residual, derivative
    fit = least_squares(lambda x: objective(x)[0], np.clip(u[indices],lower[indices],upper[indices]),
                        jac=lambda x: objective(x)[1], bounds=(lower[indices],upper[indices]),
                        max_nfev=25, ftol=1e-8, xtol=1e-8, gtol=1e-9)
    candidate = expand(fit.x)
    p = distal.geometry.forward(candidate)[0]
    after = float(np.linalg.norm(p[16+k]-p[20]-distal.gap_vectors_m[k]))
    if fit.success and np.isfinite(candidate).all() and after < error:
        info.update(applied=True, error_after_m=after, max_change_rad=float(np.max(abs(candidate-u))))
        return candidate, info
    return u, info
