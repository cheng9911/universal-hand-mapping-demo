"""Live IK with optional observed terminal motion; historical solvers stay unchanged."""
import time

import numpy as np
from scipy.optimize import least_squares


def solve_direct(robot, target, edges, previous=None, max_nfev=40, fingertips=None):
    """Use the previous pose only as a warm start, without temporal constraints."""
    return solve_pose(robot, target, edges, previous=previous, max_nfev=max_nfev, fingertips=fingertips)


def solve_pose(robot, target, edges, previous=None, max_nfev=40, fingertips=None, dt=None):
    """Pose IK, with optional observed distal motion and explicit temporal bounds.

    Keep the historical hybrid position/bone objective, analytic Jacobian,
    coupled joint representation and position bounds. Motor speed is handled
    by the SDK in direct response. An explicit dt enables the original bounded
    response's velocity constraints and temporal penalty.
    """
    target = np.asarray(target, dtype=float)
    if target.shape != (16, 3) or not np.isfinite(target).all():
        raise ValueError("Expected finite 16x3 target, metres")
    started = time.perf_counter()
    lo, hi = robot.lo.copy(), robot.hi.copy()
    initial = np.zeros_like(lo) if previous is None else np.asarray(previous, dtype=float)
    if initial.shape != lo.shape or not np.isfinite(initial).all():
        raise ValueError("Invalid previous IK pose")
    temporal = previous is not None and dt is not None
    if temporal:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Temporal IK requires positive dt")
        lo = np.maximum(lo, initial - robot.velocity * dt)
        hi = np.minimum(hi, initial + robot.velocity * dt)
    # A seed exactly at a bound gives TRF a tiny initial trust region. A small
    # interior margin lets a large pose change converge within the frame budget.
    margin = np.full_like(lo, 1e-8) if temporal else .01 * (hi - lo)
    initial = np.clip(initial, lo + margin, hi - margin)
    free = np.arange(len(initial))
    thumb_constraint = None
    if fingertips is not None and fingertips.thumb_angle_mode == 'segment':
        # L20 has one independent driver for the observed IP hinge. Constrain
        # that driver inside the optimization, preserving the original mimic
        # and temporal bounds. The other coordinates still fit shape/contact.
        # This avoids a soft shape objective undoing the angle conversion.
        row = fingertips.geometry.ip_row
        indices = np.flatnonzero(row)
        if len(indices) != 1:
            raise ValueError('Segment-angle constraint needs one independent IP driver')
        k = int(indices[0])
        requested = (fingertips.target_ip_rad - fingertips.geometry.ip_offset) / row[k]
        initial[k] = np.clip(requested, lo[k], hi[k])
        free = free[free != k]
        thumb_constraint = {'driver': robot.active[k], 'driver_rad': float(initial[k]),
                            'target_ip_rad': fingertips.target_ip_rad,
                            'temporal_bound_active': bool(abs(initial[k] - requested) > 1e-9)}

    def expand(values):
        full = initial.copy()
        full[free] = values
        return full
    parents, children = np.asarray(edges, dtype=int).T
    target_bones = target[children] - target[parents]
    cache = {}

    def calculate(u):
        if "u" not in cache or not np.array_equal(u, cache["u"]):
            forward = robot.forward if fingertips is None else fingertips.geometry.forward
            full_points, _, full_jacobian = forward(u, True)
            points, jacobian = full_points[:16], full_jacobian[:16]
            residual = np.concatenate([
                (points - target).ravel(),
                (points[children] - points[parents] - target_bones).ravel(),
            ])
            jac = np.concatenate([
                jacobian.reshape(-1, len(u)),
                (jacobian[children] - jacobian[parents]).reshape(-1, len(u)),
            ])
            if fingertips is not None:
                extra, extra_jac = fingertips.residual(u, full_points, full_jacobian)
                residual = np.concatenate([residual, extra])
                jac = np.concatenate([jac, extra_jac])
            if temporal:
                residual = np.concatenate([residual, .001 * (u - previous) / dt])
                jac = np.concatenate([jac, .001 * np.eye(len(u)) / dt])
            cache.update(u=u.copy(), residual=residual, jacobian=jac)
        return cache["residual"], cache["jacobian"]

    result = least_squares(
        lambda values: calculate(expand(values))[0], initial[free],
        jac=lambda values: calculate(expand(values))[1][:, free],
        bounds=(lo[free], hi[free]), max_nfev=max_nfev,
        ftol=1e-7, xtol=1e-7, gtol=1e-8, x_scale="jac",
    )
    fallback = not np.isfinite(result.x).all()
    u = initial if fallback else expand(result.x)
    points, q = robot.forward(u)
    status = {
        "success": bool(result.success and not fallback), "status": int(result.status),
        "nfev": result.nfev, "fallback": fallback, "seconds": time.perf_counter() - started,
        "limit_active": bool(np.any(np.minimum(u - lo, hi - u) < 1e-5)),
        "full_limit_violation_rad": float(max(np.max(robot.full_lo - q), np.max(q - robot.full_hi), 0)),
        "objective_norm_m": float(np.linalg.norm(calculate(u)[0])),
        "tracking_mpjpe_mm": float(np.linalg.norm(points - target, axis=-1).mean() * 1000),
    }
    if thumb_constraint is not None:
        status['thumb_angle_constraint'] = thumb_constraint
    return u, q, points, status
