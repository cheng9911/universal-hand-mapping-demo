"""Position-only IK using a configured robot's existing Jacobian and feasible actuators."""
import numpy as np
from scipy.optimize import least_squares


def solve_position(robot, target, *, initial=None, max_nfev=40, retry_nfev=0):
    """Return active angles, full angles, FK sites and solver status. Units m and rad."""
    target = np.asarray(target, dtype=float)
    if target.shape != (16,3) or not np.isfinite(target).all():
        raise ValueError('target must be a finite (16,3) array in metres')
    lo, hi = robot.lo, robot.hi
    if initial is None:
        margin = 0.01*(hi-lo)
        initial = np.clip(np.zeros_like(lo), lo+margin, hi-margin)
    saved = None
    def evaluate(u):
        nonlocal saved
        if saved is None or not np.array_equal(u, saved[0]):
            points, _, jac = robot.forward(u, True)
            saved = (u.copy(), (points-target).ravel(), jac.reshape(-1,len(u)))
        return saved
    opt = least_squares(lambda u:evaluate(u)[1], initial, jac=lambda u:evaluate(u)[2],
        bounds=(lo,hi), max_nfev=max_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-8, x_scale='jac')
    used = opt.nfev
    retried = False
    if not opt.success and retry_nfev > 0 and np.isfinite(opt.x).all():
        retried = True
        retry = least_squares(lambda u:evaluate(u)[1], opt.x, jac=lambda u:evaluate(u)[2],
            bounds=(lo,hi), max_nfev=retry_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-8, x_scale='jac')
        used += retry.nfev
        if np.isfinite(retry.cost) and retry.cost <= opt.cost:
            opt = retry
    if not np.isfinite(opt.x).all():
        raise FloatingPointError('non-finite IK solution')
    points, q = robot.forward(opt.x)
    return opt.x, q, points, {'success':opt.success, 'nfev':used, 'retried':retried}
