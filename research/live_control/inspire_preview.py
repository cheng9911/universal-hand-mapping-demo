"""Run the paper's four-hand bone-length model on the Inspire left hand."""

from contextlib import ExitStack
import hashlib
import json
import os
import sys
import time

import numpy as np
import yaml

from experiments.cross_robot_custom_20261030.urdf_model import Model
from experiments.geometry_condition_pilot_20261030.pilot import MLP, PARAMS, infer
from .camera import HandTracker, RealSense, StillImage, Webcam
from .inspire_hardware import CHANNELS, JOINTS, InspirePositionMap, RH56E2Session, validate_positions
from .mapping import EDGES, ROOT, MotionMapper, canonicalize
from .opposition_diagnostics import numerical_frame
from .sending import LatestCommandSender


class PaperLengthDecoder:
    """Apply the paper's 60D model using the preview's palm-frame interface."""

    def __init__(self, model_path, target_rest_robot_m, human_to_robot):
        self.model_path = model_path.resolve()
        self.net = MLP(60, 128, 48)
        with np.load(self.model_path, allow_pickle=False) as checkpoint:
            if set(checkpoint.files) != set(PARAMS):
                raise ValueError("Expected a four-hand length_best.npz checkpoint")
            for name in PARAMS:
                values = checkpoint[name]
                if values.shape != getattr(self.net, name).shape or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {name} in the 60D bone-length checkpoint")
                setattr(self.net, name, values)

        rotation = np.asarray(human_to_robot, dtype=float)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0)
                or not np.isclose(np.linalg.det(rotation), 1., atol=1e-10, rtol=0)):
            raise ValueError("Inspire human_to_robot must be a proper rotation")
        self.rest = np.asarray(target_rest_robot_m, dtype=float)
        if self.rest.shape != (16, 3):
            raise ValueError("Inspire Custom rest pose must contain 16 points")
        self.rest_training_m = self.rest @ rotation
        # The paper aligned this Custom palm with the training mean MANO palm.
        # Align the observed palm to that basis before applying the checkpoint.
        _, self.training_palm_basis = canonicalize(self.rest_training_m)
        self.robot_basis = rotation @ self.training_palm_basis

    def decode_canonical(self, source_canonical_m):
        source_training_m = np.asarray(source_canonical_m) @ self.training_palm_basis.T
        decoded_training_m = infer(self.net, source_training_m[None], self.rest_training_m[None], "length")[0]
        if not np.isfinite(decoded_training_m).all():
            raise ValueError("Decoder returned nonfinite positions")
        return decoded_training_m @ self.training_palm_basis

    def to_robot(self, decoded_canonical_m):
        return np.asarray(decoded_canonical_m) @ self.robot_basis.T


def make_mapper(a):
    with a.mapping.open() as stream:
        config = yaml.safe_load(stream)
    urdf = (ROOT / config["urdf"]).resolve()
    audit_path = ROOT / config["site_audit"]
    if not urdf.is_file():
        raise FileNotFoundError(f"Inspire left URDF asset is missing: {urdf}")
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != config["urdf_sha256"]:
        raise ValueError("Inspire URDF differs from the one used to prepare the Custom16 geometry")
    with audit_path.open() as stream:
        sites = json.load(stream)["sites"]
    robot = Model(urdf, sites)
    for joint, ratios in zip(robot.joints, np.abs(robot.A)):
        driven = ratios > 0
        cap = joint["limit"].get("velocity", np.inf)
        robot.velocity[driven] = np.minimum(robot.velocity[driven], cap / ratios[driven])
    model_path = a.model or ROOT / config["model"]
    if a.model is None and hashlib.sha256(model_path.read_bytes()).hexdigest() != config["model_sha256"]:
        raise ValueError("Inspire model differs from the verified seed7 bone-length checkpoint")
    decoder = PaperLengthDecoder(model_path, config["custom_rest_robot_m"], config["human_to_robot"])
    mapper = MotionMapper(decoder=decoder, robot=robot, fingertips=False, response=a.response,
                          smoothing_seconds=a.smoothing, joint_filter=a.joint_filter,
                          joint_min_cutoff=a.joint_min_cutoff, joint_beta=a.joint_beta,
                          observation_filter=a.observation_filter == "adaptive")
    return mapper, audit_path


def run_preview(a):
    if a.read_state:
        with RH56E2Session(a.rh56e2_bin, a.can, a.device_id) as hand:
            print(json.dumps({"robot": "inspire", "interface": a.can, "device_id": a.device_id,
                              "positions": dict(zip(CHANNELS, hand.state())),
                              "faults": dict(zip(CHANNELS, hand.faults()))}))
        return

    if a.record:
        record_conflict = f"Recording already exists: {a.record}. Choose a new --record path."
        if os.path.lexists(a.record):
            raise ValueError(record_conflict)

    import cv2
    from .display import CUSTOM_VIEWS, render_custom_preview, render_preview

    if not a.headless and not os.environ.get("DISPLAY"):
        raise RuntimeError("No GUI display; use --headless for camera preview without a window")
    mapper, audit_path = make_mapper(a)
    robot = mapper.robot
    processed = detected = mapped = custom_view = 0
    last_valid = None
    last_log = float("-inf")
    last_submit = float("-inf")
    viewer = recording = hand = position_map = sender = None
    armed = False
    hardware_error = None
    sent = 0
    title = "Inspire left | Universal control" if a.send else "Inspire left | Universal preview"
    source_label = ("RealSense RGB / MediaPipe 3D" if a.source == "realsense" and a.landmark_space == "world"
                    else f"{a.source} / {a.landmark_space}")
    input_label = f"{source_label} | 60D bone-length"

    def stop_motion(stage, error):
        nonlocal armed, hardware_error
        if hardware_error is None:
            armed = False
            sender.pause()
            hardware_error = f"{stage}: {error}"
            print(f"PAUSED | {hardware_error}", file=sys.stderr, flush=True)

    def collect_confirmations(check_error=True):
        nonlocal sent
        if sender is None:
            return
        state, events = sender.poll()
        sent = state["sent"]
        if recording:
            for event in events:
                event["event"] = "rh56e2_send"
                recording.write(json.dumps(event, allow_nan=False) + "\n")
        if check_error and state["error"] is not None:
            stop_motion("CAN transmission stopped", state["error"])

    def stop_sender():
        sender.close()
        collect_confirmations(check_error=False)

    with ExitStack() as resources:
        if a.send:
            profile = yaml.safe_load(a.mapping.read_text()).get("rh56e2_positions_at_urdf_limits")
            if profile is None:
                raise ValueError("Inspire mapping is missing rh56e2_positions_at_urdf_limits")
            position_map = InspirePositionMap(robot, profile)
            hand = resources.enter_context(RH56E2Session(a.rh56e2_bin, a.can, a.device_id))
            initial_positions = hand.state()
            hand.require_no_faults()
            print(f"RH56E2 {a.can} ID {a.device_id} | positions={initial_positions} | PAUSED", flush=True)
        if not a.headless:
            resources.callback(cv2.destroyAllWindows)
        if a.source == "realsense":
            camera = RealSense(a.width, a.height, a.fps, depth=a.landmark_space == "depth", serial=a.serial)
        elif a.source == "image":
            camera = StillImage(a.image, a.width, a.height, a.fps)
        else:
            camera = Webcam(a.camera, a.width, a.height, a.fps)
        resources.callback(camera.close)
        tracker = HandTracker("left", a.confidence, a.input_mirrored, a.landmark_space,
                              static_image_mode=a.detection_mode == "static")
        resources.callback(tracker.close)
        if not (a.headless or a.no_urdf_view or a.custom_only):
            from .urdf_view import VirtualHandViewer
            viewer = VirtualHandViewer(
                robot.path, [joint["name"] for joint in robot.joints], EDGES.tolist(),
                rest_pose=robot.forward(robot.zero)[1],
                labels={"title": "Inspire left URDF + Custom16 (orange)",
                        "controls": "B: skeleton | R: reset view"},
            )
            resources.callback(viewer.close)
        if a.record:
            a.record.parent.mkdir(parents=True, exist_ok=True)
            try:
                recording = resources.enter_context(a.record.open("x"))
            except FileExistsError as exc:
                raise ValueError(record_conflict) from exc
            assets = {"model": mapper.decoder.model_path, "geometry": a.mapping,
                      "urdf": robot.path, "site_audit": audit_path}
            session = {"event": "session", "robot": "inspire", "hand": "left", "backend": "universal",
                       "decoder": "PaperLengthDecoder", "source": a.source, "landmark_space": a.landmark_space,
                       "serial": a.serial, "input_mirrored": a.input_mirrored, "detection_mode": a.detection_mode,
                       "response": a.response, "smoothing_seconds": a.smoothing, "joint_filter": a.joint_filter,
                       "observation_filter": a.observation_filter, "send_enabled": bool(hand),
                       "assets": {name: str(path.resolve()) for name, path in assets.items()},
                       "assets_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for name, path in assets.items()}}
            if a.source == "image":
                session.update(image_path=str(a.image.resolve()), image_sha256=camera.sha256)
            if hand:
                session.update(can=a.can, device_id=a.device_id, speed=a.speed,
                               position_rate_units_per_second=a.command_rate, control_hz=a.control_hz,
                               initial_positions=initial_positions)
            recording.write(json.dumps(session, allow_nan=False) + "\n")
        if hand:
            sender = LatestCommandSender(hand, validator=validate_positions)
            resources.callback(stop_sender)
        print(f"{title} | {input_label} | model={mapper.decoder.model_path} | URDF={robot.path}", flush=True)

        while not a.max_frames or processed < a.max_frames:
            collect_confirmations()
            frame = camera.read()
            processed += 1
            observation = result = None
            valid = False
            status = "Waiting for left hand"
            try:
                observation = tracker.detect(frame)
                if observation is not None:
                    detected += 1
                    result = mapper.map(observation["points21_m"], frame.timestamp)
                    ik = result["ik"]
                    if time.monotonic() - frame.timestamp > .25:
                        status = "Stale observation"
                    elif (ik["success"] and not ik["fallback"]
                          and ik["full_limit_violation_rad"] < 1e-9
                          and result["stabilization"]["full_limit_violation_rad"] < 1e-9):
                        valid = True
                        mapped += 1
                        last_valid = frame.timestamp
                        status = "Tracking + bone-length decoder + IK"
                    else:
                        status = "IK did not converge within limits"
            except ValueError as exc:
                status = str(exc)
            if last_valid is None or frame.timestamp - last_valid > .25:
                if armed:
                    sender.pause()
                    armed = False
                mapper.reset_observation()
            target = position_map.convert(result["joint_angles_rad"]) if valid and hand else None
            if armed and target is not None and frame.timestamp - last_submit >= 1. / a.control_hz:
                try:
                    if sender.submit(target, frame.timestamp, processed):
                        last_submit = frame.timestamp
                except RuntimeError as exc:
                    stop_motion("CAN transmission stopped", exc)
            if hardware_error:
                status = hardware_error
            control_state = "ARMED" if armed else "PAUSED" if hand else "PREVIEW"
            if viewer:
                viewer_status = f"{control_state} | {status}" if hand else status
                viewer.update(result if valid else None, viewer_status, control_state, sent)
            row = {"frame": processed, "time_monotonic": frame.timestamp, "state": control_state,
                   "hand_detected": observation is not None, "status": status, "valid_ik": valid}
            if hand:
                row.update(position_target=target, commands_sent=sent)
            if result is not None:
                row.update(joint_angles_rad=result["joint_angles_rad"], ik=result["ik"])
            if recording:
                recording.write(json.dumps(numerical_frame(row, observation, result), allow_nan=False) + "\n")
            if frame.timestamp - last_log >= 1.:
                print(json.dumps(row, allow_nan=False), flush=True)
                last_log = frame.timestamp
            if a.headless:
                continue

            if a.custom_only:
                display = render_custom_preview(result["decoded_m"] if valid else None, EDGES, status,
                                                state=control_state, view=custom_view)
            else:
                display = frame.bgr.copy()
                tracker.draw(display, observation)
                if not a.no_mirror_display:
                    display = cv2.flip(display, 1)
                display = render_preview(display, control_state, status, command=target,
                                         joint_names=JOINTS if hand else robot.active, mapping_label=input_label,
                                         angles=result["joint_angles_rad"] if valid else None)
            cv2.imshow(title, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if a.custom_only and key == ord("v"):
                custom_view = (custom_view + 1) % len(CUSTOM_VIEWS)
            if key == ord(" ") and hand:
                if armed:
                    sender.pause()
                    armed = False
                    print("PAUSED | RH56E2 retains its last target", flush=True)
                elif hardware_error is None and valid and time.monotonic() - frame.timestamp <= .25:
                    stage = "Read RH56E2 feedback"
                    try:
                        measured = hand.state()
                        hand.require_no_faults()
                        mapper.seed_robot(position_map.inverse(measured))
                        stage = "Set RH56E2 speed"
                        hand.set_speed(a.speed)
                        stage = "Enable RH56E2 sender"
                        sender.arm(measured, a.command_rate)
                    except (OSError, RuntimeError, ValueError) as exc:
                        stop_motion(stage, exc)
                    else:
                        armed = True
                        last_submit = frame.timestamp
                        print("ARMED | RH56E2 ramp starting from measured positions", flush=True)

    print(json.dumps({"frames": processed, "left_hand_frames": detected, "successful_ik_frames": mapped,
                      "commands_sent": sent, "source": a.source}), flush=True)
