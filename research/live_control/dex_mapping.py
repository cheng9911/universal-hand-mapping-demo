"""dex-retargeting backend for the existing RGB -> L20 -> SDK control loop.

Only the mapping is replaced. MediaPipe, calibration, command filtering, arming
and sending stay in live_control.run. No learned checkpoint or Custom skeleton
is loaded. The optimizer's extra fixed tip frames never alter the source URDF.
"""
from pathlib import Path
import importlib
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from .mapping import ROOT, Robot
from .filtering import AdaptiveJointFilter
from .fingertips import FingertipGeometry, FINGERS
from .observation_filter import LandmarkFilter

DEFAULT_REPO = ROOT.parents[1] / 'Anytelelop/dex-retargeting'
DEFAULT_CONFIG = ROOT / 'configs/l20_left_dexpilot.yaml'
# URDF joint origins in the existing FK site's order, solely for diagnostics.
# These are names in the URDF, not an inferred or decoded human skeleton.
SITE_JOINTS = [f'{f}_{j}' for f in ('index', 'middle', 'pinky', 'ring')
               for j in ('mcp_pitch', 'pip', 'dip')] + ['thumb_cmc_pitch', 'thumb_mcp', 'thumb_ip']
MP_TO_SITES = np.array([0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3])
OPERATOR2MANO_LEFT = np.array([[0., 0., -1.], [1., 0., 0.], [0., -1., 0.]])


def operator_frame(points):
    """Same SVD palm frame as upstream SingleHandDetector, with degeneracy checks."""
    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError('dex-retargeting requires 21 finite landmarks in metres')
    palm = points[[0, 5, 9]]
    centered = palm - palm.mean(axis=0)
    _, singular, v = np.linalg.svd(centered)
    if singular[1] < 1e-5:
        raise ValueError('Degenerate palm for dex-retargeting')
    normal = v[2]
    x = palm[0] - palm[2]
    x -= (x @ normal) * normal
    x /= np.linalg.norm(x)
    z = np.cross(x, normal)
    if z @ (palm[1] - palm[2]) < 0:
        normal = -normal
        z = -z
    return np.stack([x, normal, z], axis=1)


def load_dex(repo=None):
    selected = Path(repo).expanduser().resolve() if repo is not None else DEFAULT_REPO
    source = selected / 'src'
    if repo is not None or selected.exists():
        if not (source / 'dex_retargeting/retargeting_config.py').is_file():
            raise ValueError(f'Not a dex-retargeting checkout: {selected}')
        sys.path.insert(0, str(source))
    try:
        module = importlib.import_module('dex_retargeting.retargeting_config')
    except ImportError as exc:
        raise ImportError('dex-retargeting dependencies unavailable; see DEX_RETARGETING_L20.md') from exc
    if source.is_dir() and not Path(module.__file__).resolve().is_relative_to(source.resolve()):
        raise ValueError('A different dex_retargeting is already imported; restart with the selected checkout')
    return module.RetargetingConfig, Path(module.__file__).resolve()


class DexMotionMapper:
    def __init__(self, urdf, calibration, config=None, repo=None, smoothing_seconds=0.06,
                 response='bounded', joint_filter=None, joint_min_cutoff=1.5, joint_beta=4.,
                 observation_filter=False):
        if response not in ('direct', 'bounded') or not np.isfinite(smoothing_seconds) or smoothing_seconds < 0:
            raise ValueError('Invalid dex response or smoothing time')
        self.config_path = Path(config or DEFAULT_CONFIG).resolve()
        RetargetingConfig, self.source_path = load_dex(repo)
        self.robot = Robot(urdf, mapnames=SITE_JOINTS)
        calibration.constrain(self.robot)
        self.fingertip_geometry = FingertipGeometry(self.robot, self.robot.urdf_path)
        rest, _ = self.fingertip_geometry.forward(np.zeros(len(self.robot.active)))
        rest21 = np.empty((21, 3))
        rest21[MP_TO_SITES] = rest[:16]
        rest21[[8, 12, 20, 16, 4]] = rest[16:]
        # Upstream normalizes the operator palm in MANO convention. Express that
        # frame in this L20's CAD axes, derived entirely from its zero-pose FK.
        self.mano_to_robot = (operator_frame(rest21) @ OPERATOR2MANO_LEFT).T
        self.temporary = tempfile.TemporaryDirectory(prefix='uhm-dex-l20-')
        try:
            optimizer_urdf = Path(self.temporary.name) / 'l20_with_tip_frames.urdf'
            tree = ET.parse(self.robot.urdf_path)
            root = tree.getroot()
            for mesh in root.findall('.//mesh'):
                filename = Path(mesh.attrib['filename'])
                if not filename.is_absolute():
                    mesh.set('filename', str((self.robot.urdf_path.parent / filename).resolve()))
            for finger, (link, offset) in zip(FINGERS, self.fingertip_geometry.markers):
                tip = f'uhm_{finger}_tip'
                ET.SubElement(root, 'link', name=tip)
                joint = ET.SubElement(root, 'joint', name=f'{tip}_fixed', type='fixed')
                ET.SubElement(joint, 'parent', link=link)
                ET.SubElement(joint, 'child', link=tip)
                ET.SubElement(joint, 'origin', xyz=' '.join(map(str, offset)), rpy='0 0 0')
            tree.write(optimizer_urdf, encoding='utf-8', xml_declaration=True)
            cfg = RetargetingConfig.load_from_file(self.config_path, override={
                'urdf_path': str(optimizer_urdf), 'target_joint_names': list(self.robot.active),
                'has_joint_limits': True, 'ignore_mimic_joint': False, 'add_dummy_free_joint': False})
            if cfg.type not in ('vector', 'dexpilot'):
                raise ValueError('The live L20 adapter requires dex-retargeting type: DEXPILOT or VECTOR')
            if not np.isfinite(cfg.scaling_factor) or cfg.scaling_factor <= 0:
                raise ValueError('dex scaling_factor must be finite and positive')
            self.retargeting = cfg.build()
            self.retargeting_type = self.retargeting.optimizer.retargeting_type
        except Exception:
            self.temporary.cleanup()
            raise
        self.indices = np.asarray(self.retargeting.optimizer.target_link_human_indices, dtype=int)
        if self.indices.shape[0] != 2 or np.any(self.indices < 0) or np.any(self.indices > 20):
            raise ValueError('Invalid MediaPipe vector indices in dex configuration')
        names = self.retargeting.joint_names
        self.active_indices = np.array([names.index(n) for n in self.robot.active])
        self.full_indices = np.array([names.index(j['name']) for j in self.robot.joints])
        target_names = self.retargeting.optimizer.target_joint_names
        self.target_order = np.array([self.robot.active.index(n) for n in target_names])
        self.smoothing_seconds = smoothing_seconds
        self.response = response
        self.joint_filter_mode = joint_filter or ('adaptive' if response == 'direct' else 'off')
        if self.joint_filter_mode not in ('adaptive', 'off'):
            raise ValueError('Joint filter must be adaptive or off')
        self.joint_filter = (AdaptiveJointFilter(joint_min_cutoff, joint_beta)
                             if self.joint_filter_mode == 'adaptive' else None)
        self.landmark_filter = LandmarkFilter() if observation_filter else None
        self.pinch_reference = None
        self.previous_u = None
        self.previous_time = None
        self.previous_source = None
        self.seed_robot(dict(zip(self.robot.active, np.clip(np.zeros(len(self.robot.active)), self.robot.lo, self.robot.hi))))

    @property
    def runtime_asset_paths(self):
        return {'urdf': self.robot.urdf_path, 'dex_config': self.config_path, 'dex_source': self.source_path,
                'dex_optimizer': self.source_path.with_name('optimizer.py'),
                'dex_sequence': self.source_path.with_name('seq_retarget.py')}

    def prepare_fingertips(self):
        """Tip sites are prepared once during construction; no Custom targets."""

    def close(self):
        self.temporary.cleanup()

    def reset_observation(self):
        self.previous_source = None
        self.previous_time = None
        if self.landmark_filter is not None:
            self.landmark_filter.reset()
        if self.joint_filter is not None:
            self.joint_filter.reset()
        if self.retargeting.filter is not None:
            self.retargeting.filter.reset()
        if self.retargeting_type == 'DEXPILOT':
            # Projection has hysteresis; lost tracking, failed solves and
            # feedback reseeding must not carry a previous pinch into rearm.
            self.retargeting.optimizer.projected.fill(False)

    def seed_robot(self, joint_angles):
        u = np.array([joint_angles[n] for n in self.robot.active], dtype=float)
        if not np.isfinite(u).all():
            raise ValueError('Invalid measured actuator state')
        self.previous_u = np.clip(u, self.robot.lo, self.robot.hi)
        _, q = self.robot.forward(self.previous_u)
        robot_q = np.zeros(len(self.retargeting.joint_names))
        robot_q[self.full_indices] = q
        self.retargeting.set_qpos(robot_q)
        self.reset_observation()

    def map(self, points_m, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError('Invalid observation timestamp')
        observed = np.asarray(points_m, dtype=float)
        if observed.shape != (21, 3) or not np.isfinite(observed).all():
            raise ValueError('dex-retargeting requires 21 finite landmarks in metres')
        # Reject implausible finger bones before advancing any temporal state.
        chains = [range(0, 5), range(5, 9), range(9, 13), range(13, 17), range(17, 21)]
        lengths = np.concatenate([np.linalg.norm(np.diff(observed[list(c)], axis=0), axis=1) for c in chains])
        if np.any(lengths < 1e-5) or np.any(lengths > .5):
            raise ValueError('Degenerate or implausibly large observed bones')
        elapsed = None if self.previous_time is None else timestamp - self.previous_time
        if elapsed is not None and elapsed <= 0:
            raise ValueError('Observation timestamps must increase')
        stability = None
        if self.landmark_filter is not None:
            observed, stability = self.landmark_filter.step(observed, timestamp)
        canonical = (observed - observed[0]) @ operator_frame(observed) @ OPERATOR2MANO_LEFT
        robot_observed = canonical @ self.mano_to_robot
        if self.previous_source is not None and elapsed is not None and elapsed < .25:
            alpha = 1. if self.smoothing_seconds == 0 else -np.expm1(-elapsed / self.smoothing_seconds)
            robot_observed = self.previous_source + alpha * (robot_observed - self.previous_source)
        reference = robot_observed[self.indices[1]] - robot_observed[self.indices[0]]
        lower, upper = self.robot.lo.copy(), self.robot.hi.copy()
        if self.response == 'bounded' and self.previous_u is not None:
            dt = min(elapsed if elapsed is not None else 1 / 30, .1)
            lower = np.maximum(lower, self.previous_u - self.robot.velocity * dt)
            upper = np.minimum(upper, self.previous_u + self.robot.velocity * dt)
        limits = np.stack([lower[self.target_order], upper[self.target_order]], axis=1)
        # Upstream expands limits by 1e-3 by default; retain exact UHM limits.
        self.retargeting.joint_limits = limits
        self.retargeting.optimizer.set_joint_limit(limits, epsilon=0.)
        started = time.perf_counter()
        try:
            output = np.asarray(self.retargeting.retarget(reference), dtype=float)
            code = int(self.retargeting.optimizer.opt.last_optimize_result())
        except (RuntimeError, ValueError) as exc:
            self.seed_robot(dict(zip(self.robot.active, self.previous_u)))
            raise ValueError(f'dex-retargeting failed: {exc}') from exc
        # Upstream catches RuntimeError and returns its last pose. The NLopt
        # status must therefore be checked; a held fallback is not a new solve.
        success = code in (1, 2, 3, 4) and output.shape == (len(self.retargeting.joint_names),) and np.isfinite(output).all()
        if not success:
            self.seed_robot(dict(zip(self.robot.active, self.previous_u)))
            raise ValueError(f'dex-retargeting did not converge (NLopt status {code}); no command sent')
        angles = output[self.active_indices]
        if np.any(angles < lower - 1e-5) or np.any(angles > upper + 1e-5):
            self.seed_robot(dict(zip(self.robot.active, self.previous_u)))
            raise ValueError('dex-retargeting returned angles outside control limits; no command sent')
        raw_u = np.clip(angles, lower, upper)
        u = raw_u.copy()
        if self.joint_filter is not None:
            u = np.clip(self.joint_filter.step(u, timestamp), lower, upper)
        robot_points, q = self.robot.forward(u)
        violation = float(max(np.max(self.robot.full_lo - q), np.max(q - self.robot.full_hi), 0.))
        if violation > 1e-9:
            self.seed_robot(dict(zip(self.robot.active, self.previous_u)))
            raise ValueError('dex-retargeting violates a passive URDF joint limit; no command sent')
        self.previous_u = u.copy()
        self.previous_time = timestamp
        self.previous_source = robot_observed.copy()
        return {'backend': 'dex-retargeting', 'canonical_m': canonical,
                'observed_filtered21_m': observed.copy(), 'dex_reference_vectors_m': reference,
                'robot_points_m': robot_points, 'u': u, 'q_full': q,
                'joint_angles_rad': dict(zip(self.robot.active, map(float, u))),
                'joint_angles_rad_raw': dict(zip(self.robot.active, map(float, raw_u))),
                'ik': {'success': True, 'fallback': False, 'status': code, 'response': self.response,
                       'method': f'dex-retargeting/{self.retargeting_type.lower()}',
                       'retargeting_type': self.retargeting_type, 'seconds': time.perf_counter() - started,
                       'full_limit_violation_rad': violation},
                'stabilization': {'joint_filter': self.joint_filter_mode, 'applied': self.joint_filter is not None,
                                  'max_adjustment_rad': float(np.max(abs(u - raw_u))),
                                  'full_limit_violation_rad': violation},
                'observation_stability': stability}
