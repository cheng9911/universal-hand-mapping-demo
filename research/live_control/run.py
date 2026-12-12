"""Run live hand mapping for LinkerHand L20 or Inspire RH56E2."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from .camera import Webcam, RealSense, StillImage, HandTracker
from .hardware import G20Calibration, G20SDK, CommandLimiter, load_sdk, validate_command
from .mapping import ROOT, EDGES, MotionMapper
from .filtering import CommandDeadband
from .opposition_diagnostics import numerical_frame, save_snapshot
from .sending import LatestCommandSender


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=["l20", "inspire"], default="l20",
                        help="Select the robot model and hardware driver")
    parser.add_argument("--source", choices=["webcam", "realsense", "image"],
                        help="Default: webcam for L20, RealSense for Inspire")
    parser.add_argument("--image", type=Path, help="Photo file for --source image")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--serial", help="Optional RealSense serial")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--landmark-space", choices=["world", "depth", "thumb-depth"],
                        help="thumb-depth: world four fingers, wrist/thumb depth only; hold thumb on depth loss")
    parser.add_argument("--input-mirrored", action="store_true", help="Only for an already mirrored camera stream")
    parser.add_argument("--no-mirror-display", action="store_true")
    parser.add_argument("--confidence", type=float, default=0.7)
    parser.add_argument("--detection-mode", choices=['tracking','static'],
                        help="tracking: video ROI tracking; static: redetect each frame for comparison")
    parser.add_argument("--response", choices=["bounded", "direct"],
                        help="bounded: URDF velocity + command ramp; direct: SDK controls motion speed")
    parser.add_argument("--smoothing", type=float,
                        help="Skeleton filter time constant, seconds; default bounded=0.06, direct=0")
    parser.add_argument("--joint-filter", choices=["adaptive", "off"],
                        help="IK-output angle filter; default direct=adaptive, bounded=off")
    parser.add_argument("--joint-min-cutoff", type=float, default=1.5,
                        help="Adaptive filter minimum cutoff in Hz; lower suppresses more resting jitter")
    parser.add_argument("--joint-beta", type=float, default=4.0,
                        help="Adaptive cutoff gain for angle speed in rad/s; higher follows fast motion more closely")
    parser.add_argument("--observation-filter", choices=['adaptive', 'off'], default='off',
                        help="Stabilize all 21 landmarks before decoding and opposition targets")
    parser.add_argument("--contact-refinement", choices=['on', 'off'], default='off',
                        help="Refine unambiguous near-contact model targets within URDF limits")
    parser.add_argument("--command-deadband", type=int,
                        help="Hold per-channel SDK target changes within this many units; default direct=2, bounded=0")
    parser.add_argument("--no-fingertips", action="store_true",
                        help="Use the legacy Custom16-only IK without observed thumb IP or opposition targets")
    parser.add_argument("--pinch-reference", type=Path,
                        help="Explicitly confirmed camera contact-reference JSON; separate from SDK joint calibration")
    parser.add_argument("--opposition-profile", type=Path,
                        help="Operator-confirmed local physical contact profile from teach_opposition")
    parser.add_argument("--thumb-angle-mode", choices=["joint", "segment"], default="joint",
                        help="joint: current live baseline; segment: experimental mesh-angle constraint, physical regression reported")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--backend", choices=['universal', 'dex-retargeting'], default='universal',
                        help="Mapping method; dex-retargeting bypasses the learned Custom decoder")
    parser.add_argument("--dex-config", type=Path, help="L20 dex retargeting configuration; default DEXPILOT")
    parser.add_argument("--dex-repo", type=Path, help="dex-retargeting checkout; defaults to sibling Anytelelop/dex-retargeting")
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--sdk-root", default="/home/franka/linker_hand_python_sdk")
    parser.add_argument("--can", default="can0")
    parser.add_argument("--device-id", type=int, default=1, help="Inspire RH56E2 CAN device ID")
    parser.add_argument("--rh56e2-bin", type=Path, default=ROOT / "work/rh56e2_build/rh56e2",
                        help="Path to the RH56E2-SocketCAN executable")
    parser.add_argument("--send", action="store_true", help="Connect the selected hand; Space enables motion")
    parser.add_argument("--send-mode", choices=['sync', 'latest'],
                        help="L20 defaults to sync; Inspire sends the latest target in a separate thread")
    parser.add_argument("--speed", type=int,
                        help="Device motor speed set when motion is armed (L20: 220, Inspire: 800)")
    parser.add_argument("--command-rate", type=float,
                        help="Maximum target change in device units per second (L20: 60, Inspire: 1000)")
    parser.add_argument("--control-hz", type=float, help="Maximum send frequency; defaults to 60 for L20 and 20 for Inspire")
    parser.add_argument("--headless", action="store_true", help="Preview only, without GUI")
    parser.add_argument("--no-urdf-view", action="store_true", help="Disable the separate 3D URDF window")
    parser.add_argument("--custom-only", action="store_true",
                        help="Preview only the decoded Custom16 skeleton in the camera window (Universal backend)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N camera frames; 0 runs until quit")
    parser.add_argument("--record", type=Path, help="Optional new JSONL file; numerical data only, no images")
    parser.add_argument("--probe-sdk", action="store_true", help="Import SDK/G20 classes; no camera or bus opens")
    parser.add_argument("--read-state", action="store_true", help="Read robot state, then exit without movement")
    a = parser.parse_args(argv)
    inspire = a.robot == "inspire"
    a.source = a.source or ("realsense" if inspire else "webcam")
    inspire_realsense = inspire and a.source == "realsense"
    a.landmark_space = a.landmark_space or "world"
    a.detection_mode = a.detection_mode or ("static" if inspire_realsense else "tracking")
    a.response = a.response or ("direct" if inspire else "bounded")
    a.send_mode = a.send_mode or ("latest" if inspire else "sync")
    a.speed = a.speed if a.speed is not None else (800 if inspire else 220)
    a.command_rate = a.command_rate if a.command_rate is not None else (1000. if inspire else 60.)
    a.control_hz = a.control_hz if a.control_hz is not None else (20. if inspire else 60.)
    if inspire:
        if a.probe_sdk:
            parser.error("--probe-sdk is for L20; use --read-state to check the Inspire connection")
        if a.send and a.read_state:
            parser.error("Select either --send or --read-state")
        if a.send and a.send_mode != "latest":
            parser.error("Inspire uses --send-mode latest")
        if not 1 <= a.device_id <= 16383:
            parser.error("RH56E2 device ID must be within 1..16383")
        if a.backend != "universal":
            parser.error("Inspire preview uses --backend universal")
        if (a.pinch_reference or a.opposition_profile or a.contact_refinement != "off"
                or a.thumb_angle_mode != "joint" or a.landmark_space == "thumb-depth"):
            parser.error("Inspire uses Custom16 IK with whole-hand world or depth observations")
        a.no_fingertips = True
        a.mapping = a.mapping or ROOT / "configs/inspire_left_preview.yaml"
    if (a.source == "image") != (a.image is not None):
        parser.error("--source image and --image PATH must be used together")
    if a.source == "image":
        a.detection_mode = "static"
    if a.custom_only and (a.backend != 'universal' or a.headless):
        parser.error('--custom-only requires the Universal backend and a GUI')
    if a.mapping is None:
        a.mapping = ROOT / ('configs/l20_left_sdk_angles_hardware_trial.yaml'
                            if a.backend == 'dex-retargeting' else 'configs/g20_left_live.yaml')
    if a.backend == 'dex-retargeting':
        if a.landmark_space == 'thumb-depth':
            parser.error('dex-retargeting uses all 21 landmarks together; use world or depth')
        if (a.model or a.pinch_reference or a.opposition_profile or a.contact_refinement != 'off'
                or a.thumb_angle_mode != 'joint' or a.no_fingertips):
            parser.error('Custom decoder/fingertip correction options are unavailable with dex-retargeting')
    elif a.dex_config or a.dex_repo:
        parser.error('dex-config and dex-repo require --backend dex-retargeting')
    if a.smoothing is None:
        a.smoothing = 0.0 if a.response == "direct" else 0.06
    if a.joint_filter is None:
        a.joint_filter = "adaptive" if a.response == "direct" and not inspire else "off"
    if a.command_deadband is None:
        a.command_deadband = 2 if a.response == "direct" else 0
    if not math.isfinite(a.smoothing) or a.smoothing < 0:
        parser.error("smoothing must be finite and nonnegative")
    if not math.isfinite(a.joint_min_cutoff) or a.joint_min_cutoff <= 0 or not math.isfinite(a.joint_beta) or a.joint_beta < 0:
        parser.error("joint-min-cutoff must be finite and positive; joint-beta must be finite and nonnegative")
    if not 0 <= a.command_deadband < 255:
        parser.error("command-deadband must be within 0..254")
    if not 0.5 <= a.confidence <= 1:
        parser.error("confidence must be 0.5..1")
    min_speed = 1 if inspire else 10
    max_device_value = 1000 if inspire else 255
    if not min_speed <= a.speed <= max_device_value:
        parser.error(f"speed must be within {min_speed}..{max_device_value}")
    if not 0 < a.control_hz <= 60 or not 0 < a.command_rate <= max_device_value or a.max_frames < 0:
        parser.error("invalid control rate, command rate or maximum frame count")
    if a.source != "realsense" and a.landmark_space in ("depth", "thumb-depth"):
        parser.error("depth landmarks require --source realsense")
    if a.headless and a.send:
        parser.error("--send uses the GUI's Space pause/resume control; headless is preview only")
    if a.opposition_profile and (a.no_fingertips or a.thumb_angle_mode != "joint"):
        parser.error("opposition-profile requires fingertips and thumb-angle-mode joint")
    if a.width <= 0 or a.height <= 0 or a.fps <= 0:
        parser.error("camera dimensions and fps must be positive")
    return a


def run(a):
    if a.robot == "inspire":
        from .inspire_preview import run_preview
        return run_preview(a)
    if a.probe_sdk:
        api, driver = load_sdk(a.sdk_root)
        print(json.dumps({"sdk": api.__name__, "driver": driver.__name__, "hand_joint": "G20",
                          "hand_type": "left", "bus_opened": False}))
        return
    if a.read_state:
        sdk = G20SDK(a.sdk_root, a.can)
        try:
            print(json.dumps({"hand_joint": "G20", "hand_type": "left", "state": sdk.state()}))
        finally:
            sdk.close()
        return

    import cv2
    from .display import CUSTOM_VIEWS, render_custom_preview, render_preview
    if not a.headless and not os.environ.get("DISPLAY"):
        raise RuntimeError("No GUI display; use --headless for camera preview without a window")
    calibration_options = {'require_decoder_assets': False} if a.backend == 'dex-retargeting' else {}
    calibration = G20Calibration(a.mapping, **calibration_options)
    mapping_sha256 = hashlib.sha256(a.mapping.read_bytes()).hexdigest()
    assets = calibration.runtime_paths(a.model)
    if a.backend == 'dex-retargeting':
        from .dex_mapping import DexMotionMapper
        mapper = DexMotionMapper(assets['urdf'], calibration, config=a.dex_config, repo=a.dex_repo,
                                 smoothing_seconds=a.smoothing, response=a.response, joint_filter=a.joint_filter,
                                 joint_min_cutoff=a.joint_min_cutoff, joint_beta=a.joint_beta,
                                 observation_filter=a.observation_filter == 'adaptive')
        assets = mapper.runtime_asset_paths
        model_path = skeleton_path = None
    else:
        mapper_class = MotionMapper
        if a.landmark_space == 'thumb-depth':
            from .thumb_depth import ThumbDepthMapper
            mapper_class = ThumbDepthMapper
        mapper = mapper_class(assets['model'], a.smoothing, response=a.response, joint_filter=a.joint_filter,
                              joint_min_cutoff=a.joint_min_cutoff, joint_beta=a.joint_beta, fingertips=not a.no_fingertips,
                              pinch_reference=a.pinch_reference, thumb_angle_mode=a.thumb_angle_mode,
                              observation_filter=a.observation_filter == 'adaptive',
                              contact_refinement=a.contact_refinement == 'on', skeleton=assets['skeleton'], urdf=assets['urdf'])
        model_path, skeleton_path = str(mapper.decoder.model_path), str(mapper.decoder.skeleton_path)
    if mapper.pinch_reference is not None:
        mapper.pinch_reference.validate_source(a.source, a.landmark_space, a.camera, a.input_mirrored)
    deadband = CommandDeadband(a.command_deadband)
    calibration.constrain(mapper.robot)
    if a.landmark_space == 'thumb-depth':
        calibration.constrain(mapper.thumb_mapper.robot)
    mapper.prepare_fingertips()
    teaching = None
    if a.opposition_profile:
        from .opposition_teaching import OppositionTeaching, bindings
        teaching = OppositionTeaching(
            a.opposition_profile,
            bindings(a.mapping, mapper.decoder.model_path, a.pinch_reference, mapper.robot.urdf_path),
            {key: getattr(a, key) for key in ('source', 'landmark_space', 'camera', 'input_mirrored')})
    if a.send:
        calibration.require_usable()
    camera = tracker = sdk = recording = viewer = sender = None
    processed = detected = mapped = sent = 0
    armed = False
    limiter = None
    last_valid = None
    last_sent_command = last_sent_time = None
    last_log = last_send = 0.0
    rate_frames = rate_sent = 0
    rates = None

    def collect_sender(check_error=True):
        nonlocal sent, last_sent_command, last_sent_time
        if sender is None:
            return
        state, events = sender.poll()
        sent, last_sent_command, last_sent_time = state['sent'], state['last_command'], state['last_time']
        if recording:
            for event in events:
                recording.write(json.dumps(event, allow_nan=False) + '\n')
        if check_error and state['error'] is not None:
            raise RuntimeError(f"SDK sender failed: {state['error']}")

    try:
        if not a.headless and not a.no_urdf_view and not a.custom_only:
            from .urdf_view import VirtualHandViewer
            viewer_options = {'urdf_only': True} if a.backend == 'dex-retargeting' else {}
            viewer = VirtualHandViewer(mapper.robot.urdf_path,
                                       [joint["name"] for joint in mapper.robot.joints], EDGES.tolist(), **viewer_options)
        if a.source == "image":
            camera = StillImage(a.image, a.width, a.height, a.fps)
        if a.record:
            a.record.parent.mkdir(parents=True, exist_ok=True)
            recording = a.record.open("x")
            recording.write(json.dumps({"event": "session", "source": a.source, "hand": "left", "robot": "G20",
                                        **({"image_path": str(a.image.resolve()), "image_sha256": camera.sha256,
                                            "input_size_wh": list(camera.bgr.shape[1::-1])} if a.source == "image" else {}),
                                        "landmark_space": a.landmark_space, "mapping": str(a.mapping),
                                        "mapping_sha256": mapping_sha256, "mapping_status": calibration.status,
                                        "backend": a.backend, "model": model_path, "send_enabled": a.send,
                                        "urdf": str(mapper.robot.urdf_path), "skeleton": skeleton_path,
                                        "dex_config": str(mapper.config_path) if a.backend == 'dex-retargeting' else None,
                                        "dex_source": str(mapper.source_path) if a.backend == 'dex-retargeting' else None,
                                        "retargeting_type": mapper.retargeting_type if a.backend == 'dex-retargeting' else None,
                                        "assets_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name,path in assets.items()},
                                        "response": a.response, "sdk_speed": a.speed, "send_mode": a.send_mode,
                                        "smoothing_seconds": a.smoothing, "control_hz": a.control_hz,
                                        "joint_filter": a.joint_filter, "joint_min_cutoff_hz": a.joint_min_cutoff,
                                        "joint_beta": a.joint_beta, "command_deadband_units": a.command_deadband,
                                        "fingertip_tracking": a.backend == 'universal' and not a.no_fingertips,
                                        "thumb_angle_mode": a.thumb_angle_mode,
                                        "opposition_profile": None if teaching is None else str(teaching.filename),
                                        "pinch_reference": None if a.pinch_reference is None else str(a.pinch_reference),
                                        "command_units_per_second": a.command_rate if a.response == "bounded" else None}) + "\n")
        if a.send:
            sdk = G20SDK(a.sdk_root, a.can)
            # Successful full feedback is required before the first arm event.
            sdk.state()
            if a.send_mode == 'latest':
                sender = LatestCommandSender(sdk, clock=time.monotonic)
        tracker = HandTracker("left", a.confidence, a.input_mirrored, a.landmark_space,
                              static_image_mode=a.detection_mode == 'static')
        if a.source == "webcam":
            camera = Webcam(a.camera, a.width, a.height, a.fps)
        elif a.source == "realsense":
            camera = RealSense(a.width, a.height, a.fps, a.landmark_space in ("depth", "thumb-depth"), a.serial)
        print("Left G20 | SDK L20 angle table | " + ("CONNECTED, PAUSED: Space to arm" if a.send else "PREVIEW: no CAN connection"), flush=True)
        print(f"Mapping={a.mapping} | status={calibration.status}", flush=True)
        if a.landmark_space == 'thumb-depth':
            print('THUMB DEPTH ONLY: depth ids 0..4; other four fingers use world; missing thumb depth holds thumb target',flush=True)
        print(f"Backend={a.backend} | URDF={mapper.robot.urdf_path} | model={model_path} | skeleton={skeleton_path}", flush=True)
        if a.backend == 'dex-retargeting':
            print(f'dex retargeting_type={mapper.retargeting_type} | config={mapper.config_path} | URDF-only 3D preview', flush=True)
        if calibration.status == 'sdk_angle_model_hardware_trial':
            print('L20 SDK-ANGLE URDF HARDWARE TRIAL | physical validation pending', flush=True)
        if calibration.status == 'urdf_range_hardware_trial':
            print('L20 RANGE ALIGNMENT HARDWARE TRIAL | joint physical calibration remains unmeasured', flush=True)
        print(f"Response={a.response} | SDK speed={a.speed} | smoothing={a.smoothing:g}s | "
              + (f"command ramp={a.command_rate:g} units/s + URDF velocity limits" if a.response == "bounded"
                 else "direct IK target; motor speed controlled by SDK"), flush=True)
        print(f"Send mode={a.send_mode} | " + ('actual sends recorded as sdk_send events'
              if sender is not None else 'synchronous SDK calls'), flush=True)
        print(f"Joint filter={a.joint_filter} | min cutoff={a.joint_min_cutoff:g}Hz | "
              f"beta={a.joint_beta:g} | command deadband={a.command_deadband} units", flush=True)
        print("Fingertip tracking=" + (f'dex {mapper.retargeting_type} targets (no Custom decoder)' if a.backend == 'dex-retargeting' else
                                      "OFF (legacy)" if a.no_fingertips else "ON: thumb IP bend + opposition targets"), flush=True)
        print(f"Observation filter={a.observation_filter}", flush=True)
        if a.backend == 'universal':
            print(f"URDF contact refinement={a.contact_refinement}", flush=True)
            print(f"Thumb angle mode={a.thumb_angle_mode} | joint rotation and marker-segment bend are logged separately", flush=True)
        if teaching is not None:
            print(f"Local physical contacts={teaching.filename}; URDF still shows the uncorrected model target", flush=True)
        if mapper.pinch_reference is not None:
            print(f"Camera pinch reference={a.pinch_reference} | confirmed fingers="
                  + ", ".join(mapper.pinch_reference.config["fingers"]), flush=True)
        print("P: pause sending and save opposition observation/target/command/fresh-feedback snapshot", flush=True)
        rate_started = time.monotonic()
        custom_view = 0
        while not a.max_frames or processed < a.max_frames:
            collect_sender()
            capture_started = time.perf_counter()
            frame = camera.read()
            timing = {"camera_wait": (time.perf_counter() - capture_started) * 1000,
                      "detect": None, "mapping": None, "sdk_send": None, "frame_age_before_send": None}
            processed += 1
            observation = result = desired = raw_command = filtered_command = sent_command = queued_command = None
            teaching_info = None
            error = "No left hand"
            try:
                stage_started = time.perf_counter()
                observation = tracker.detect(frame)
                timing["detect"] = (time.perf_counter() - stage_started) * 1000
                if observation is not None:
                    detected += 1
                    stage_started = time.perf_counter()
                    if a.landmark_space == 'thumb-depth':
                        result = mapper.map(observation["points21_m"], frame.timestamp,
                                            thumb_points_m=observation.get('thumb_depth_points21_m'))
                    else:
                        result = mapper.map(observation["points21_m"], frame.timestamp)
                    observation['spike_held'] = bool((result.get('observation_stability') or {}).get('spike_held'))
                    desired = calibration.convert(result["joint_angles_rad"])
                    filtered_command = desired.copy()
                    raw_command = calibration.convert(result["joint_angles_rad_raw"])
                    timing["mapping"] = (time.perf_counter() - stage_started) * 1000
                    fresh = time.monotonic() - frame.timestamp <= 0.25
                    valid = (fresh and result["ik"]["success"] and not result["ik"]["fallback"]
                             and result["ik"]["full_limit_violation_rad"] < 1e-9
                             and result["stabilization"]["full_limit_violation_rad"] < 1e-9)
                    if valid:
                        if teaching is not None:
                            desired, teaching_info = teaching.step(desired, result.get('fingertips'), frame.timestamp)
                        desired = deadband.step(desired, exact_channels=(teaching_info['exact_contact_channels']
                                                                        if teaching_info else ()))
                        mapped += 1
                        last_valid = frame.timestamp
                        error = ""
                        if armed and frame.timestamp - last_send >= 1 / a.control_hz:
                            if sender is not None:
                                if sender.submit(desired, frame.timestamp, processed):
                                    queued_command = desired.copy()
                            else:
                                command = (validate_command(desired) if a.response == "direct"
                                           else limiter.step(desired, frame.timestamp))
                                timing["frame_age_before_send"] = (time.monotonic() - frame.timestamp) * 1000
                                stage_started = time.perf_counter()
                                sdk.send(command)
                                timing["sdk_send"] = (time.perf_counter() - stage_started) * 1000
                                sent_command = command
                                last_sent_command = command.copy()
                                last_sent_time = time.monotonic()
                                sent += 1
                            last_send = frame.timestamp
                    else:
                        error = "Stale frame: no command sent" if not fresh else "IK not converged: no command sent"
            except ValueError as exc:
                error = str(exc)
            if last_valid is None or time.monotonic() - last_valid > 0.25:
                if sender is not None:
                    sender.pause()
                armed = False
                limiter = None
                mapper.reset_observation()
                deadband.reset()
                if teaching is not None:
                    teaching.reset()
            collect_sender()
            state = "ARMED" if armed else "PAUSED" if a.send else "PREVIEW"
            tracking_status = (f'Tracking + dex-retargeting {mapper.retargeting_type} OK' if a.backend == 'dex-retargeting'
                               else "Tracking + decoder + IK OK")
            if observation is not None and observation.get('spike_held'):
                tracking_status = "LANDMARK SPIKE HELD"
            if result is not None and result.get("fingertips") is not None:
                distal = result["fingertips"]
                tracking_status = (f"Thumb bend: src {distal['observed_thumb_ip_rad']:.2f} | "
                                   f"mesh {distal['solved_thumb_segment_signed_rad']:.2f} | "
                                   f"IP q {distal['solved_thumb_ip_rad']:.2f} rad")
                if distal['thumb_angle_target_clipped']:
                    tracking_status += " | ANGLE LIMITED"
                pair = max(range(4), key=lambda k: distal["opposition_weights"][k])
                if distal["opposition_weights"][pair] > 0:
                    pair_status = (f"{distal['opposition_fingers'][pair]} gap "
                                   f"{distal['solved_gap_m'][pair] * 1000:.1f} mm / "
                                   f"target {distal['target_gap_m'][pair] * 1000:.1f} mm")
                    tracking_status = pair_status + " | " + tracking_status
                    if distal["model_target_reached"][pair] is False:
                        tracking_status = "MODEL TARGET MISSED | " + tracking_status
                    if distal['target_gap_m'][pair] > .002:
                        tracking_status = "NONZERO GAP TARGET | " + tracking_status
                if observation is not None and observation.get('spike_held'):
                    tracking_status += " | LANDMARK SPIKE HELD"
            if result is not None and result.get('thumb_depth_mapping') is not None:
                tracking_status = (('THUMB DEPTH OK; FOUR FINGERS WORLD | '
                    if result['thumb_depth_mapping']['state']=='depth' else 'HOLD THUMB: DEPTH MISSING/REJECTED; FOUR FINGERS WORLD | ')
                    + tracking_status)
            if viewer is not None:
                if teaching_info is not None:
                    tracking_status += " | LOCAL SDK CONTACT CORRECTION (mesh = model target)"
                viewer.update(result if not error else None, error or tracking_status, state, sent)
            rate_now = time.monotonic()
            if rate_now - rate_started >= 1:
                rates = {"camera_loop_hz": (processed - rate_frames) / (rate_now - rate_started),
                         "command_send_hz": (sent - rate_sent) / (rate_now - rate_started)}
                rate_started, rate_frames, rate_sent = rate_now, processed, sent
            row = {"frame": processed, "time_monotonic": frame.timestamp, "state": state,
                   "backend": a.backend,
                   "source": a.source, "landmark_space": a.landmark_space,
                   "mapping_status": calibration.status,
                   "camera": a.camera, "input_mirrored": a.input_mirrored,
                   "image_size_wh": [frame.bgr.shape[1], frame.bgr.shape[0]],
                   "hand_detected": observation is not None, "status": error or "OK",
                   "sdk_command_target": desired, "sdk_command_sent": sent_command, "sent_count": sent,
                   "send_mode": a.send_mode, "sdk_command_queued": queued_command,
                   "sdk_command_raw": raw_command, "sdk_command_filtered": filtered_command,
                   "opposition_teaching": teaching_info,
                   "response": a.response, "rates": rates, "timing_ms": timing}
            if observation is not None and 'thumb_depth' in observation:
                row['thumb_depth'] = observation['thumb_depth']
            if result is not None and 'thumb_depth_mapping' in result:
                row['thumb_depth_mapping'] = result['thumb_depth_mapping']
            if result is not None:
                row.update(joint_angles_rad=result["joint_angles_rad"],
                           joint_angles_rad_raw=result["joint_angles_rad_raw"],
                           ik=result["ik"], stabilization=result["stabilization"], fingertips=result.get("fingertips"))
                row.update(observation_stability=result.get('observation_stability'),
                           contact_refinement=result.get('contact_refinement'))
            if recording:
                recording.write(json.dumps(numerical_frame(row, observation, result), allow_nan=False) + "\n")
            if frame.timestamp - last_log >= 1:
                print(json.dumps(row, allow_nan=False), flush=True)
                last_log = frame.timestamp
            key = -1
            if a.custom_only:
                display = render_custom_preview(None if result is None else result["decoded_m"],
                                                EDGES, error, state, view=custom_view)
                cv2.imshow("UHM Custom16 preview", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("v"):
                    custom_view = (custom_view + 1) % len(CUSTOM_VIEWS)
            elif not a.headless:
                display = frame.bgr.copy()
                tracker.draw(display, observation)
                if not a.no_mirror_display:
                    display = cv2.flip(display, 1)
                display = render_preview(
                    display, state, error or tracking_status,
                    command=desired if not error else None,
                    angles=result["joint_angles_rad"] if result is not None and not error else None,
                    mapping_label=("L20 range trial | TARGET pose (0..255)"
                                   if calibration.status == 'urdf_range_hardware_trial' else
                                   "L20 SDK-angle URDF trial | TARGET pose (0..255)"
                                   if calibration.status == 'sdk_angle_model_hardware_trial' else None),
                )
                cv2.imshow("UHM camera to LinkerHand G20", display)
                key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("p"):
                if sender is not None:
                    sender.pause()
                    collect_sender()
                    row['sent_count'] = sent
                armed = False
                limiter = None
                deadband.reset()
                if teaching is not None:
                    teaching.reset()
                print("PAUSED for opposition capture; holding the last command. Reading feedback only..."
                      if sdk is not None else "Saving preview opposition snapshot; no CAN connection.", flush=True)
                path, snapshot = save_snapshot(row, observation, result, mapper, calibration,
                                              last_sent_command, last_sent_time, a.can if sdk is not None else None)
                print(f"Opposition snapshot: {path}", flush=True)
                print(json.dumps({"model_task": snapshot.get("model_task"),
                                  "hardware_assessment": snapshot.get("hardware_comparison", {}).get("assessment"),
                                  "feedback_error": snapshot.get("feedback_error")}, allow_nan=False), flush=True)
                mapper.reset_observation()
                last_valid = None
                print("Capture complete; remains PAUSED. Space resumes after valid tracking."
                      if sdk is not None else "Preview snapshot saved.", flush=True)
            if key == ord(" ") and sdk is not None:
                if armed:
                    if sender is not None:
                        sender.pause()
                        collect_sender()
                    armed = False
                    limiter = None
                    deadband.reset()
                    if teaching is not None:
                        teaching.reset()
                    print("PAUSED; holding the last command", flush=True)
                elif last_valid is not None and frame.timestamp - last_valid < 0.25:
                    measured = sdk.state()
                    now = time.monotonic()
                    mapper.seed_robot(calibration.inverse(measured))
                    deadband.reset()
                    if teaching is not None:
                        teaching.reset()
                    limiter = (CommandLimiter(measured, now, a.command_rate)
                               if a.response == "bounded" and sender is None else None)
                    sdk.api.set_speed(speed=[a.speed] * 5)
                    if sender is not None:
                        sender.arm(measured, a.command_rate if a.response == 'bounded' else None)
                    armed = True
                    last_send = now
                    print(f"ARMED from current G20 feedback | response={a.response} | SDK speed={a.speed}", flush=True)
    finally:
        if sender is not None:
            sender.close()
            collect_sender(check_error=False)
        if camera is not None:
            camera.close()
        if tracker is not None:
            tracker.close()
        if sdk is not None:
            sdk.close()
        if recording is not None:
            recording.close()
        if viewer is not None:
            viewer.close()
        if a.backend == 'dex-retargeting':
            mapper.close()
        if not a.headless:
            cv2.destroyAllWindows()
        print(json.dumps({"frames": processed, "left_hand_frames": detected, "successful_ik_frames": mapped,
                          "commands_sent": sent, "source": a.source}), flush=True)


def main(argv=None):
    a = arguments(argv)
    try:
        run(a)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, FileNotFoundError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
