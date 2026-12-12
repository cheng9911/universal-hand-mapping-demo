"""Webcam/RealSense RGB sources and MediaPipe's bundled hand tracker."""
from dataclasses import dataclass
import hashlib
import time

import numpy as np


@dataclass
class Frame:
    bgr: np.ndarray
    timestamp: float
    depth: object = None
    intrinsics: object = None


class StillImage:
    """Replay one immutable RGB input, paced like the live sources."""

    def __init__(self, path, width, height, fps):
        import cv2
        data = path.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
        if bgr is None:
            raise ValueError(f"Cannot decode image: {path}")
        self.sha256 = hashlib.sha256(data).hexdigest()
        h, w = bgr.shape[:2]
        scale = min(1., width / w, height / h)
        if scale < 1.:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        self.bgr = bgr
        self.period = 1. / fps
        self.next_frame = 0.

    def read(self):
        delay = self.next_frame - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        now = time.monotonic()
        self.next_frame = now + self.period
        return Frame(self.bgr, now)

    def close(self):
        pass


class Webcam:
    def __init__(self, index=0, width=640, height=480, fps=30):
        import cv2
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Cannot open webcam {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        ok, bgr = self.cap.read()
        if not ok:
            raise RuntimeError("Camera frame acquisition failed")
        return Frame(bgr, time.monotonic())

    def close(self):
        self.cap.release()


class RealSense:
    def __init__(self, width=640, height=480, fps=30, depth=False, serial=None):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        if depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.depth_enabled = depth
        self.aligner = rs.align(rs.stream.color) if depth else None
        try:
            self.pipeline.start(config)
        except RuntimeError as exc:
            raise RuntimeError("Cannot start RealSense; check device connection and stream resolution") from exc

    def read(self):
        frames = self.pipeline.wait_for_frames(timeout_ms=2000)
        if self.aligner:
            frames = self.aligner.process(frames)
        color = frames.get_color_frame()
        if not color:
            raise RuntimeError("No RealSense color frame")
        depth = frames.get_depth_frame() if self.depth_enabled else None
        intrinsics = color.profile.as_video_stream_profile().intrinsics
        return Frame(np.asanyarray(color.get_data()), time.monotonic(), depth, intrinsics)

    def close(self):
        self.pipeline.stop()


def anatomical_hand(label, input_mirrored=False):
    # Legacy Hands assumes mirrored/selfie input for its handedness labels.
    # We process raw camera frames and mirror only the preview display.
    if label not in ("Left", "Right"):
        raise ValueError("Unknown handedness")
    return label.lower() if input_mirrored else {"Left": "right", "Right": "left"}[label]


class DepthLandmarkError(ValueError):
    def __init__(self, message, landmark_id):
        super().__init__(message)
        self.landmark_id = int(landmark_id)


def deproject_landmarks(frame, normalized_points, landmark_ids=None):
    import pyrealsense2 as rs
    if frame.depth is None:
        raise ValueError("Depth landmarks require aligned RealSense depth")
    h, w = frame.bgr.shape[:2]
    points = []
    normalized_points = np.asarray(normalized_points)
    ids = range(len(normalized_points)) if landmark_ids is None else landmark_ids
    for landmark_id in ids:
        x, y = normalized_points[landmark_id, :2]
        if not (0 <= x < 1 and 0 <= y < 1):
            raise DepthLandmarkError("Landmark outside the depth image", landmark_id)
        px, py = int(x * w), int(y * h)
        samples = [frame.depth.get_distance(xx, yy)
                   for yy in range(max(0, py - 2), min(h, py + 3))
                   for xx in range(max(0, px - 2), min(w, px + 3))]
        samples = [z for z in samples if np.isfinite(z) and 0.1 <= z <= 2.0]
        if len(samples) < 3:
            raise DepthLandmarkError("Missing depth around a hand landmark", landmark_id)
        points.append(rs.rs2_deproject_pixel_to_point(frame.intrinsics, [float(x * w), float(y * h)],
                                                    float(np.median(samples))))
    return np.asarray(points)


def thumb_depth_points(frame, normalized_points, world_points, max_reprojection_rmse_px=10.):
    """Measure depth only at wrist/thumb; return thumb directions in world frame.

    A 3D/2D pose fit uses the *monocular* wrist/four-finger observations to
    estimate world-to-camera rotation. It reads no other finger's depth.
    Depth bone directions are rotated back, retaining world bone lengths.
    """
    import cv2
    import pyrealsense2 as rs
    if frame.intrinsics is None:
        raise ValueError('Thumb depth requires RealSense intrinsics')
    world = np.asarray(world_points, dtype=float)
    xy = np.asarray(normalized_points, dtype=float)
    if world.shape != (21, 3) or xy.shape != (21, 3) or not np.isfinite(world).all() or not np.isfinite(xy).all():
        raise ValueError('Thumb depth requires 21 finite world/image landmarks')
    measured = deproject_landmarks(frame, xy, landmark_ids=range(5))
    vectors = np.diff(measured, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths < .0005) or np.any(lengths > .15):
        raise ValueError('Implausible measured wrist/thumb bone')
    ids = np.r_[0, np.arange(5, 21)]
    intr = frame.intrinsics
    # Undistorted normalized rays let RealSense handle its own lens model.
    rays = np.array([rs.rs2_deproject_pixel_to_point(intr,
        [float(x*intr.width), float(y*intr.height)], 1.) for x,y in xy[ids,:2]])
    image = np.ascontiguousarray(rays[:,:2]/rays[:,2:])
    object_points = np.ascontiguousarray(world[ids])
    if np.linalg.svd(object_points-object_points.mean(0), compute_uv=False)[1] < 1e-5:
        raise ValueError('Degenerate monocular hand for thumb-depth alignment')
    try:
        success, rotation_vector, translation = cv2.solvePnP(
            object_points, image, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
        if success:
            rotation_vector, translation = cv2.solvePnPRefineLM(object_points,image,np.eye(3),None,
                rotation_vector,translation,
                criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT,30,1e-12))
    except cv2.error as exc:
        raise ValueError('Thumb-depth camera alignment failed') from exc
    if not success:
        raise ValueError('Thumb-depth camera alignment failed')
    rotation = cv2.Rodrigues(rotation_vector)[0]
    projected = object_points@rotation.T+translation.reshape(3)
    if not np.isfinite(projected).all() or np.any(projected[:,2] <= .01):
        raise ValueError('Thumb-depth alignment is behind the camera')
    residual = (projected[:,:2]/projected[:,2:]-image)*[intr.fx,intr.fy]
    rmse = float(np.sqrt(np.mean(residual**2)))
    if rmse > max_reprojection_rmse_px:
        raise ValueError(f'Thumb-depth alignment reprojection RMSE {rmse:.1f}px exceeds limit')
    output = world.copy()
    source_lengths = np.linalg.norm(np.diff(world[:5],axis=0),axis=1)
    if np.any(source_lengths < .0005) or np.any(source_lengths > .15):
        raise ValueError('Implausible monocular wrist/thumb bone')
    directions = (vectors/lengths[:,None])@rotation
    for i in range(1,5):
        output[i] = output[i-1]+directions[i-1]*source_lengths[i-1]
    return output, dict(valid=True, sampled_landmark_ids=list(range(5)),
        depth_points_camera_m=measured.tolist(), world_to_camera_rotation=rotation.tolist(),
        alignment_reprojection_rmse_px=rmse,
        method='depth thumb directions, world lengths, 3D/2D alignment; other fingers unchanged')


class HandTracker:
    def __init__(self, hand="left", confidence=0.7, input_mirrored=False, landmark_space="world",
                 static_image_mode=False, max_num_hands=2):
        import mediapipe as mp
        self.mp = mp
        self.hand = hand
        self.confidence = confidence
        self.input_mirrored = input_mirrored
        self.landmark_space = landmark_space
        if landmark_space not in ('world', 'depth', 'thumb-depth'):
            raise ValueError('Unknown landmark space')
        self.static_image_mode = bool(static_image_mode)
        self.tracker = mp.solutions.hands.Hands(static_image_mode=static_image_mode, max_num_hands=max_num_hands,
                                              model_complexity=1, min_detection_confidence=confidence,
                                              min_tracking_confidence=confidence)

    def detect(self, frame):
        import cv2
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.tracker.process(rgb)
        candidates = []
        if result.multi_hand_landmarks and result.multi_hand_world_landmarks and result.multi_handedness:
            for image, world, handedness in zip(result.multi_hand_landmarks, result.multi_hand_world_landmarks,
                                                result.multi_handedness):
                classification = handedness.classification[0]
                hand = anatomical_hand(classification.label, self.input_mirrored)
                if hand == self.hand and classification.score >= self.confidence:
                    candidates.append((classification.score, image, world))
        if not candidates:
            return None
        score, image, world = max(candidates, key=lambda item: item[0])
        normalized = np.array([[p.x, p.y, p.z] for p in image.landmark])
        points = np.array([[p.x, p.y, p.z] for p in world.landmark])
        if normalized.shape != (21, 3) or points.shape != (21, 3) or not np.isfinite(normalized).all() or not np.isfinite(points).all():
            raise ValueError("Invalid hand landmark coordinates")
        extra = {}
        if self.landmark_space == "depth":
            points = deproject_landmarks(frame, normalized)
        elif self.landmark_space == 'thumb-depth':
            try:
                hybrid, info = thumb_depth_points(frame, normalized, points)
                extra = dict(thumb_depth_points21_m=hybrid, thumb_depth=info)
            except ValueError as exc:
                extra = dict(thumb_depth_points21_m=None, thumb_depth=dict(valid=False,
                    error=str(exc), failed_landmark_id=getattr(exc,'landmark_id',None),
                    sampled_landmark_ids=list(range(5))))
        return {"points21_m": points, "normalized21": normalized, "handedness_score": float(score),
                "hand": self.hand, "timestamp": frame.timestamp,
                "detection_mode": 'static' if self.static_image_mode else 'tracking', **extra}

    def draw(self, bgr, observation):
        import cv2
        if observation is None:
            return
        h, w = bgr.shape[:2]
        # Draw this frame's actual detector output. Image-only smoothing can
        # change a short terminal segment's apparent direction during motion.
        points = (observation['normalized21'][:, :2] * [w, h]).astype(int)
        for a, b in self.mp.solutions.hands.HAND_CONNECTIONS:
            cv2.line(bgr, tuple(points[a]), tuple(points[b]), (80, 220, 80), 2)
        for x, y in points:
            cv2.circle(bgr, (int(x), int(y)), 3, (30, 80, 255), -1)

    def close(self):
        self.tracker.close()
