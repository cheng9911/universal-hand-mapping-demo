"""Fixed-Custom decoder with bounded/direct IK; runtime coordinates are metres."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/shared_motion_expansion"))
from calibrate_and_validate_shared_to_custom import calibrate_frame
from train_shared_human_motion import directions, make_features, EDGES
from robot import Robot
from .ik import solve_direct, solve_pose
from .filtering import AdaptiveJointFilter
from .fingertips import FingertipGeometry
from .observation_filter import LandmarkFilter
from .contact_refinement import refine_contact

# MediaPipe: wrist, index MCP/PIP/DIP, middle, pinky, ring, thumb CMC/MCP/IP.
# Tips are excluded from the historical 16-point decoder and consumed
# separately as terminal observations by FingertipGeometry.
MEDIAPIPE_TO_16 = np.array([0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3])
PARAMETERS = ("w1", "b1", "w2", "b2", "w3", "b3", "input_mean", "input_std", "output_mean", "output_std")


def canonicalize(points):
    points = np.asarray(points, dtype=float)
    if points.shape != (16, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 16 finite joint origins in metres")
    bone_lengths = np.linalg.norm(points[EDGES[:, 1]] - points[EDGES[:, 0]], axis=1)
    if np.any(bone_lengths < 1e-5) or np.any(bone_lengths > 0.5):
        raise ValueError("Degenerate or implausibly large observed bones")
    canonical, basis = calibrate_frame(points)
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6) or np.linalg.det(basis) < 0.99:
        raise ValueError("Cannot construct a nondegenerate palm coordinate frame")
    return canonical, basis


class FixedCustomDecoder:
    def __init__(self, model=None, skeleton=None, *, target_rest=None):
        self.model_path = Path(model or ROOT / "artifacts/raw_skeleton_shared_to_custom.npz")
        self.skeleton_path = Path(skeleton or ROOT / "artifacts/custom_mano_left_skeleton.npz")
        with np.load(self.model_path) as z:
            self.weights = {k: z[k].copy() for k in PARAMETERS}
        if self.weights["w1"].shape != (60, 128) or self.weights["w3"].shape != (128, 48):
            raise ValueError("This adapter requires the historical 60-input fixed-Custom decoder")
        if target_rest is None:
            with np.load(self.skeleton_path) as z:
                target_rest = z["joint_positions"]
        self.rest = np.asarray(target_rest, dtype=float).copy()
        # Construct the inverse of this checkpoint's palm canonicalization.
        # Never borrow the later expansion experiment's human_to_robot matrix.
        _, self.robot_basis = canonicalize(self.rest)
        self.target_lengths_mm = np.linalg.norm(self.rest[EDGES[:, 1]] - self.rest[EDGES[:, 0]], axis=1) * 1000

    def decode_canonical(self, source_canonical_m):
        w = self.weights
        q = directions(np.asarray(source_canonical_m)[None])
        features = make_features(q, self.target_lengths_mm[None])
        x = (features - w["input_mean"]) / w["input_std"]
        x = np.tanh(x @ w["w1"] + w["b1"])
        x = np.tanh(x @ w["w2"] + w["b2"])
        # Saved fixed-Custom output statistics are in millimetres.
        result = ((x @ w["w3"] + w["b3"]) * w["output_std"] + w["output_mean"]).reshape(16, 3) / 1000
        if not np.isfinite(result).all():
            raise ValueError("Decoder returned nonfinite positions")
        return result

    def to_robot(self, decoded_canonical_m):
        points = np.asarray(decoded_canonical_m)
        return (points - points[..., :1, :]) @ self.robot_basis.T


class MotionMapper:
    def __init__(self, model=None, smoothing_seconds=0.06, response="bounded",
                 joint_filter=None, joint_min_cutoff=1.5, joint_beta=4.0, fingertips=True, pinch_reference=None,
                 thumb_angle_mode="joint", observation_filter=False, contact_refinement=False, skeleton=None, urdf=None,
                 *, decoder=None, robot=None):
        if not np.isfinite(smoothing_seconds) or smoothing_seconds < 0:
            raise ValueError("Smoothing time must be finite and nonnegative")
        if response not in ("bounded", "direct"):
            raise ValueError("Response must be bounded or direct")
        if joint_filter is None:
            joint_filter = "adaptive" if response == "direct" else "off"
        if joint_filter not in ("adaptive", "off"):
            raise ValueError("Joint filter must be adaptive or off")
        self.decoder = FixedCustomDecoder(model, skeleton) if decoder is None else decoder
        self.robot = Robot(urdf, skeleton) if robot is None else robot
        self.smoothing_seconds = smoothing_seconds
        self.response = response
        self.joint_filter_mode = joint_filter
        self.joint_filter = (AdaptiveJointFilter(joint_min_cutoff, joint_beta)
                             if joint_filter == "adaptive" else None)
        self.use_fingertips = bool(fingertips)
        if thumb_angle_mode not in ('joint', 'segment'):
            raise ValueError('Thumb angle mode must be joint or segment')
        self.thumb_angle_mode = thumb_angle_mode
        from .pinch_reference import PinchReference
        self.pinch_reference = PinchReference(pinch_reference) if pinch_reference is not None else None
        if self.pinch_reference is not None and not self.use_fingertips:
            raise ValueError("Camera pinch references require fingertip tracking")
        self.fingertip_geometry = None
        self.previous_source = None
        self.previous_u = None
        self.previous_time = None
        self.landmark_filter = LandmarkFilter() if observation_filter else None
        self.contact_refinement = contact_refinement

    def prepare_fingertips(self):
        """Prepare mesh-derived sites before capture, avoiding first-frame work."""
        if self.use_fingertips and self.fingertip_geometry is None:
            self.fingertip_geometry = FingertipGeometry(self.robot, self.robot.urdf_path)

    def reset_observation(self):
        self.previous_source = None
        self.previous_time = None
        if self.landmark_filter is not None:
            self.landmark_filter.reset()
        if self.joint_filter is not None:
            self.joint_filter.reset()

    def seed_robot(self, joint_angles):
        u = np.array([joint_angles[name] for name in self.robot.active], dtype=float)
        if not np.isfinite(u).all():
            raise ValueError("Invalid measured actuator state")
        self.previous_u = np.clip(u, self.robot.lo, self.robot.hi)
        self.reset_observation()

    def map(self, points_m, timestamp):
        if not np.isfinite(timestamp):
            raise ValueError("Invalid observation timestamp")
        observed = np.asarray(points_m, dtype=float)
        observation_stability = None
        if observed.shape == (21, 3) and self.landmark_filter is not None:
            observed, observation_stability = self.landmark_filter.step(observed, timestamp)
        points21 = observed if observed.shape == (21, 3) else None
        canonical, palm_basis = canonicalize(observed[MEDIAPIPE_TO_16] if points21 is not None else observed)
        elapsed = None if self.previous_time is None else timestamp - self.previous_time
        if elapsed is not None and elapsed <= 0:
            raise ValueError("Observation timestamps must increase")
        if self.previous_source is not None and elapsed is not None and elapsed < 0.25:
            alpha = 1.0 if self.smoothing_seconds == 0 else -np.expm1(-elapsed / self.smoothing_seconds)
            canonical = self.previous_source + alpha * (canonical - self.previous_source)
        decoded = self.decoder.decode_canonical(canonical)
        target = self.decoder.to_robot(decoded)
        distal = None
        if points21 is not None and self.use_fingertips:
            self.prepare_fingertips()
            distal = self.fingertip_geometry.observe(points21, palm_basis, self.decoder.robot_basis, target,
                                                     reference=self.pinch_reference, thumb_angle_mode=self.thumb_angle_mode)
        dt = min(elapsed if elapsed is not None else 1 / 30, 0.1)
        if self.response == "direct":
            u, q, robot_points, status = solve_direct(self.robot, target, EDGES, previous=self.previous_u, fingertips=distal)
        elif distal is not None:
            u, q, robot_points, status = solve_pose(self.robot, target, EDGES, previous=self.previous_u,
                                                   dt=dt if self.previous_u is not None else None, fingertips=distal)
        else:
            u, q, robot_points, status = self.robot.solve(target, previous=self.previous_u,
                                                        dt=dt if self.previous_u is not None else None)
        status["response"] = self.response
        raw_u = u.copy()
        accepted = status["success"] and not status["fallback"] and status["full_limit_violation_rad"] < 1e-9
        refinement = {}
        # Respect temporal bounds in bounded mode, including the final
        # post-filter contact correction. Never relax passive mimic limits.
        lower, upper = self.robot.lo, self.robot.hi
        if self.response == 'bounded' and self.previous_u is not None:
            lower = np.maximum(lower, self.previous_u-self.robot.velocity*dt)
            upper = np.minimum(upper, self.previous_u+self.robot.velocity*dt)
        if accepted and self.contact_refinement:
            raw_u, refinement['raw'] = refine_contact(self.robot, raw_u, distal, lower, upper, max_step=.12)
            u = raw_u.copy()
            robot_points, q = self.robot.forward(u)
        # An iteration-limit output can be logged but must not advance the
        # accepted robot state or reach the hardware sender.
        if accepted:
            if self.joint_filter is not None:
                # Filter only the independent coordinates, then recompute all
                # passive joints and FK from the unchanged coupling relation.
                u = np.clip(self.joint_filter.step(raw_u, timestamp), self.robot.lo, self.robot.hi)
                robot_points, q = self.robot.forward(u)
            if self.contact_refinement:
                u, refinement['display'] = refine_contact(self.robot, u, distal,
                                                          max_step=.08)
                if self.response == 'bounded':
                    u = np.clip(u, lower, upper)
                robot_points, q = self.robot.forward(u)
            # The optimizer warm start remains the raw converged solution;
            # filtering is not an extra velocity constraint on the next solve.
            self.previous_u = raw_u.copy()
        stabilization = {
            "joint_filter": self.joint_filter_mode,
            "applied": bool(accepted and self.joint_filter is not None),
            "max_adjustment_rad": float(np.max(abs(u - raw_u))),
            "tracking_mpjpe_mm": float(np.linalg.norm(robot_points - target, axis=-1).mean() * 1000),
            "full_limit_violation_rad": float(max(np.max(self.robot.full_lo - q), np.max(q - self.robot.full_hi), 0)),
        }
        self.previous_time = timestamp
        self.previous_source = canonical.copy()
        result = {"canonical_m": canonical, "decoded_m": decoded, "target_robot_m": target,
                "robot_points_m": robot_points, "u": u, "q_full": q,
                "joint_angles_rad": dict(zip(self.robot.active, map(float, u))),
                "joint_angles_rad_raw": dict(zip(self.robot.active, map(float, raw_u))),
                "ik": status, "stabilization": stabilization}
        result.update(observation_stability=observation_stability, contact_refinement=refinement)
        if points21 is not None:
            result['observed_filtered21_m'] = points21.copy()
        if distal is not None:
            robot21, _ = distal.geometry.forward(u)
            result.update(target_robot21_m=distal.display21_m, robot_points21_m=robot21,
                          fingertips=distal.diagnostics(u, robot21))
        return result
