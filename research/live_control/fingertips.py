"""Observed terminal motion supplements the unchanged learned Custom16 output."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


FINGERS = ("index", "middle", "pinky", "ring", "thumb")
TIP_IDS = np.array([8, 12, 20, 16, 4])
DISTAL_IDS = np.array([7, 11, 19, 15, 3])
DISTAL_16 = np.array([3, 6, 9, 12, 15])
TIP_EDGES = tuple(zip(DISTAL_16.tolist(), range(16, 21)))


@lru_cache(maxsize=5)
def distal_marker(mesh_path):
    """Centroid of the L20 distal mesh's +Z end cap (top 2% unique vertices).

    This is a geometric endpoint marker, not a measured pad/contact location.
    The supplied L20 meshes use metres, identity visual transforms and +Z
    distal extension. Fail explicitly if the mesh format changes.
    """
    data = Path(mesh_path).read_bytes()
    if len(data) < 84:
        raise ValueError("Incomplete L20 distal STL")
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + count * 50:
        raise ValueError("Expected binary L20 distal STL in metres")
    record = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    vertices = np.unique(np.frombuffer(data, dtype=record, offset=84)["vertices"].reshape(-1, 3), axis=0)
    if not np.isfinite(vertices).all() or not len(vertices):
        raise ValueError("Invalid L20 mesh vertices")
    cap = vertices[vertices[:, 2] >= np.quantile(vertices[:, 2], .98)]
    marker = cap.mean(axis=0).astype(float)
    if not .005 < np.linalg.norm(marker) < .1:
        raise ValueError("Implausible L20 endpoint marker")
    return tuple(marker)


class FingertipGeometry:
    def __init__(self, robot, urdf_directory):
        self.robot = robot
        selected = Path(urdf_directory)
        path = selected if selected.suffix == '.urdf' else selected / 'linkerhand_l20_left.urdf'
        self.urdf_path = path.resolve()
        directory = path.parent
        urdf = ET.parse(path).getroot()
        markers = []
        for finger in FINGERS:
            link = finger + "_distal"
            visual = urdf.find(f"link[@name='{link}']/visual")
            mesh = visual.find("geometry/mesh")
            point = np.array(distal_marker(str(directory / mesh.attrib["filename"])))
            point *= np.fromstring(mesh.attrib.get("scale", "1 1 1"), sep=" ")
            origin = visual.find("origin")
            if origin is not None:
                point = (Rotation.from_euler("xyz", np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")).apply(point)
                         + np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" "))
            markers.append((link, tuple(point)))
        self.markers = markers
        self.lengths = np.linalg.norm([point for _, point in markers], axis=1)
        # Use exactly the same L20 FK, axes and mimic matrix, adding only sites.
        self.forward = type(robot.forward)(robot.joints, robot.root, robot.A, robot.b, robot.mapnames, markers)
        self.ip_index = [j["name"] for j in robot.joints].index("thumb_ip")
        self.ip_row = robot.A[self.ip_index]
        self.ip_offset = robot.b[self.ip_index]
        # Camera observations are angles between point segments, whereas a
        # URDF joint angle measures rotation from its CAD zero. Derive the
        # marker-segment zero in the hinge plane from this very URDF and marker.
        # This is NOT a physical motor zero or SDK calibration coefficient.
        ip = urdf.find("joint[@name='thumb_ip']")
        axis = np.fromstring(ip.find('axis').attrib['xyz'], sep=' ')
        axis /= np.linalg.norm(axis)
        origin = ip.find('origin')
        origin_rotation = Rotation.from_euler('xyz', np.fromstring(origin.attrib.get('rpy', '0 0 0'), sep=' '))
        proximal = origin_rotation.inv().apply(np.fromstring(origin.attrib['xyz'], sep=' '))
        terminal = np.asarray(markers[-1][1], dtype=float)
        proximal = proximal - axis * (proximal @ axis)
        terminal = terminal - axis * (terminal @ axis)
        if min(np.linalg.norm(proximal), np.linalg.norm(terminal)) < 1e-6:
            raise ValueError('Thumb marker segments cannot define an IP hinge-plane angle')
        self.thumb_segment_zero_rad = float(np.arctan2(axis @ np.cross(proximal, terminal), proximal @ terminal))
        rest, _ = robot.forward(np.zeros(len(robot.active)))
        self.palm_width = float(np.linalg.norm(rest[1] - rest[7]))

    def thumb_angles(self, u, points21=None):
        points21 = self.forward(u)[0] if points21 is None else points21
        proximal, terminal = points21[15] - points21[14], points21[20] - points21[15]
        joint = float(self.ip_row @ u + self.ip_offset)
        return {'joint_rad': joint,
                'segment_signed_rad': self.thumb_segment_zero_rad + joint,
                'segment_unsigned_rad': float(np.arctan2(np.linalg.norm(np.cross(proximal, terminal)),
                                                        proximal @ terminal))}

    def observe(self, points21, palm_basis, robot_basis, target16, reference=None, thumb_angle_mode='joint'):
        points = np.asarray(points21, dtype=float)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            raise ValueError("Fingertip tracking requires 21 finite observed points")
        bones = points[TIP_IDS] - points[DISTAL_IDS]
        lengths = np.linalg.norm(bones, axis=1)
        if np.any(lengths < .0005) or np.any(lengths > .15):
            raise ValueError("Missing or implausible observed terminal bone")
        width = float(np.linalg.norm(points[5] - points[17]))
        if not .015 < width < .25:
            raise ValueError("Invalid observed palm width for opposition")
        proximal = points[3] - points[2]
        if np.linalg.norm(proximal) < .0005:
            raise ValueError("Degenerate observed thumb proximal bone")
        distal = bones[-1]
        observed_ip = float(np.arctan2(np.linalg.norm(np.cross(proximal, distal)), proximal @ distal))
        if thumb_angle_mode not in ('joint', 'segment'):
            raise ValueError('Thumb angle mode must be joint or segment')
        requested_ip = observed_ip - self.thumb_segment_zero_rad if thumb_angle_mode == 'segment' else observed_ip
        # Include the independent driver's actual current limits, including a
        # future measured interval, rather than only the passive joint limit.
        lo = float(np.where(self.ip_row >= 0, self.ip_row * self.robot.lo,
                            self.ip_row * self.robot.hi).sum() + self.ip_offset)
        hi = float(np.where(self.ip_row >= 0, self.ip_row * self.robot.hi,
                            self.ip_row * self.robot.lo).sum() + self.ip_offset)
        target_ip = float(np.clip(requested_ip, lo, hi))
        directions_robot = (bones / lengths[:, None]) @ palm_basis @ robot_basis.T
        # These five points come from observed terminal directions; they are
        # explicitly not extra predictions of the historical 16-point network.
        tips = target16[DISTAL_16] + directions_robot * self.lengths[:, None]
        display = np.concatenate([target16, tips])
        source_gap_vectors = points[TIP_IDS[:4]] - points[4]
        gaps = np.linalg.norm(source_gap_vectors, axis=1)
        ratio = gaps / width
        raw_vectors = source_gap_vectors.copy()
        if reference is not None:
            source_gap_vectors, ratio = reference.adjust_vectors(source_gap_vectors, width)
        # Real camera observations can carry a substantial depth gap during
        # opposition. Do not turn task tracking off at 45% of the palm width.
        # This wider transition does not itself assert contact or zero the gap.
        gate = np.clip((.9 - ratio) / .6, 0, 1)
        gate = gate * gate * (3 - 2 * gate)
        # Keep nearby but uninvolved fingers from competing with the closest
        # opposition. Equal-distance contacts retain equal priority; no hard
        # finger selection or discrete pose switching is introduced.
        gate *= np.exp(-((ratio - ratio.min()) / .25) ** 2)
        gap_vectors = source_gap_vectors @ palm_basis @ robot_basis.T * (self.palm_width / width)
        return FingertipTargets(self, observed_ip, target_ip, gap_vectors, gate, display, width,
                               gaps, np.linalg.norm(raw_vectors, axis=1) * self.palm_width / width,
                               None if reference is None else reference.filename, thumb_angle_mode, requested_ip)


@dataclass
class FingertipTargets:
    geometry: FingertipGeometry
    observed_ip_rad: float
    target_ip_rad: float
    gap_vectors_m: np.ndarray
    pair_gates: np.ndarray
    display21_m: np.ndarray
    observed_palm_width_m: float
    observed_gaps_m: np.ndarray
    unadjusted_target_gaps_m: np.ndarray
    reference_path: object
    thumb_angle_mode: str
    requested_ip_rad: float

    def residual(self, u, points21, jacobian21):
        geo = self.geometry
        # The distal angle is independently observed from MCP-IP-TIP. Keep the
        # original IP/MCP coupling, allowing the other thumb drives to adapt.
        bend = .12 * (geo.ip_row @ u + geo.ip_offset - self.target_ip_rad)
        delta = points21[16:20] - points21[20]
        # Near opposition, a small shape-tracking improvement must not outweigh
        # several millimetres of endpoint error. Preserve the observed vector
        # (including nonzero gaps) and smoothly raise its priority as it closes.
        weight = (4 + 8 * self.pair_gates) * self.pair_gates
        gap = weight[:, None] * (delta - self.gap_vectors_m)
        gap_jac = weight[:, None, None] * (jacobian21[16:20] - jacobian21[20])
        return np.concatenate([[bend], gap.ravel()]), np.concatenate([(.12 * geo.ip_row)[None], gap_jac.reshape(-1, len(u))])

    def diagnostics(self, u, points21):
        vectors = points21[16:20] - points21[20]
        errors = np.linalg.norm(vectors - self.gap_vectors_m, axis=1)
        target_gaps = np.linalg.norm(self.gap_vectors_m, axis=1)
        solved_gaps = np.linalg.norm(vectors, axis=1)
        angles = self.geometry.thumb_angles(u, points21)
        return {
            "source": "observed_MediaPipe21_terminal_motion",
            "observed_thumb_ip_rad": self.observed_ip_rad,
            "target_thumb_ip_rad": self.target_ip_rad,
            "solved_thumb_ip_rad": float(self.geometry.ip_row @ u + self.geometry.ip_offset),
            "thumb_angle_mode": self.thumb_angle_mode,
            "thumb_segment_zero_rad": self.geometry.thumb_segment_zero_rad,
            "requested_thumb_ip_rad": self.requested_ip_rad,
            "thumb_angle_target_clipped": bool(abs(self.requested_ip_rad - self.target_ip_rad) > 1e-9),
            "solved_thumb_segment_signed_rad": angles['segment_signed_rad'],
            "solved_thumb_segment_unsigned_rad": angles['segment_unsigned_rad'],
            "thumb_angle_target_error_rad": angles['joint_rad'] - self.target_ip_rad,
            "thumb_angle_target_reached": bool(abs(angles['joint_rad'] - self.target_ip_rad) <= .035),
            "thumb_angle_basis": "current_L20_URDF_and_geometric_mesh_marker_not_physical_angle_measurement",
            "opposition_fingers": list(FINGERS[:4]),
            "opposition_weights": self.pair_gates.tolist(),
            "opposition_residual_weights": ((4 + 8 * self.pair_gates) * self.pair_gates).tolist(),
            "target_vectors_m": self.gap_vectors_m.tolist(),
            "observed_palm_width_m": self.observed_palm_width_m,
            "observed_gap_m": self.observed_gaps_m.tolist(),
            "unadjusted_target_gap_m": self.unadjusted_target_gaps_m.tolist(),
            "pinch_reference": None if self.reference_path is None else str(self.reference_path),
            "target_gap_m": target_gaps.tolist(),
            "custom_gap_m": np.linalg.norm(self.display21_m[16:20] - self.display21_m[20], axis=1).tolist(),
            "solved_gap_m": solved_gaps.tolist(),
            "opposition_vector_error_m": errors.tolist(),
            # Optimizer convergence alone does not establish task achievement.
            # This checks model markers only; it never asserts physical contact.
            "model_target_reached": [bool(e <= .002) if g >= .8 else None
                                     for e, g in zip(errors, self.pair_gates)],
            # Matching a 23 mm vector is successful tracking, not a request
            # for closure. Keep the historical tracking metric above intact.
            "closure_target_requested": [bool(t <= .002 and g >= .8)
                                         for t,g in zip(target_gaps,self.pair_gates)],
            "model_closure_reached": [bool(s <= .002) if t <= .002 and g >= .8 else None
                                      for s,t,g in zip(solved_gaps,target_gaps,self.pair_gates)],
        }
