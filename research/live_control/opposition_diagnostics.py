"""Save opposition evidence while motion is paused; CAN access is read-only."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .hardware import G20_JOINTS, require_can_up, validate_command


def numerical_frame(row, observation, result):
    """Use the same numerical payload for continuous records and snapshots."""
    frame = dict(row)
    if observation is not None:
        frame["observed21_m"] = np.asarray(observation["points21_m"]).tolist()
        if "normalized21" in observation:
            frame["observed_normalized21"] = np.asarray(observation["normalized21"]).tolist()
        frame["handedness_score"] = observation.get("handedness_score")
        if observation.get('thumb_depth_points21_m') is not None:
            frame['observed_thumb_depth21_m'] = np.asarray(observation['thumb_depth_points21_m']).tolist()
        if 'thumb_depth' in observation:
            frame['thumb_depth'] = observation['thumb_depth']
    if result is not None:
        for name in ("canonical_m", "decoded_m", "target_robot_m", "robot_points_m", "q_full",
                     "target_robot21_m", "robot_points21_m", "observed_filtered21_m",
                     "thumb_depth_canonical_m", "thumb_depth_decoded_m", "world_target_robot_m",
                     "dex_reference_vectors_m"):
            if name in result:
                frame[name] = np.asarray(result[name]).tolist()
    return frame


def compare_feedback(calibration, command, snapshots, geometry):
    """Compare packet values, never treating SDK-inverted angles as measurements."""
    latest = snapshots[-1]
    stationary = (len(snapshots) >= 2 and
                  max(abs(a - b) for a, b in zip(snapshots[-2]["position"], latest["position"])) <= 2)
    result = {"feedback_stationary": stationary, "nonzero_faults": latest["nonzero_faults"],
              "angle_basis": "inverse_selected_L20_table_unmeasured_on_physical_hand"}

    def table_pose(values):
        angles = calibration.inverse(values)
        u = np.array([angles[name] for name in geometry.robot.active])
        points, q = geometry.forward(u)
        violation = max(np.max(geometry.robot.full_lo - q), np.max(q - geometry.robot.full_hi), 0)
        return {"joint_angles_rad_from_table": angles,
                "marker_gap_m": np.linalg.norm(points[16:20] - points[20], axis=1).tolist(),
                "urdf_limit_violation_rad": float(violation)}

    result["feedback_reconstructed_with_table"] = table_pose(latest["position"])
    if command is None:
        result["assessment"] = "no_position_command_sent_in_this_session"
        return result
    command = validate_command(command)
    result["last_command_reconstructed_with_table"] = table_pose(command)
    channels = [{"channel": i, "joint": joint, "sent": command[i], "feedback": latest["position"][i],
                 "error_units": latest["position"][i] - command[i]}
                for i, joint in enumerate(G20_JOINTS) if joint]
    result["channels"] = channels
    result["max_command_feedback_error_units"] = max(abs(c["error_units"]) for c in channels)
    result["thumb_channels"] = [c for c in channels if c["joint"].startswith("thumb")]
    if latest["nonzero_faults"]:
        result["assessment"] = "nonzero_fault_feedback_requires_inspection"
    elif not stationary:
        result["assessment"] = "feedback_not_stationary_retry_after_holding_pose"
    elif result["max_command_feedback_error_units"] > 5:
        result["assessment"] = "feedback_differs_from_last_sent_command"
    else:
        result["assessment"] = "feedback_matches_command_physical_geometry_still_unverified"
    return result


def save_snapshot(row, observation, result, mapper, calibration, last_command, last_send_time,
                  can_channel=None, output_directory=None):
    """Caller pauses sending first. Never sends positions, speed or torque.

    Wait one second before two fresh feedback reads so a just-sent position is
    not immediately judged as a tracking failure. Movement between those reads
    is reported explicitly. A delay alone is not proof that motion has settled.
    """
    from .mapping import ROOT
    payload = {"event": "opposition_snapshot", "captured_at_utc": datetime.now(timezone.utc).isoformat(),
               "frame": numerical_frame(row, observation, result),
               "last_position_command": last_command, "last_send_time_monotonic": last_send_time,
               "motion_paused_for_capture": can_channel is not None,
               "position_commands_sent_by_diagnostic": 0,
               "mapping": str(calibration.filename),
               "physical_joint_calibration": calibration.config.get("joint_calibration"),
               "interpretation": "Model marker gaps and table-inverted feedback do not measure physical fingertip contact."}
    if hasattr(mapper, 'runtime_asset_paths'):
        paths = dict(mapper.runtime_asset_paths, mapping=calibration.filename)
        payload['backend'] = 'dex-retargeting'
    else:
        paths = {"urdf": mapper.robot.urdf_path, "mapping": calibration.filename,
                 "model": mapper.decoder.model_path, "skeleton": mapper.decoder.skeleton_path}
    if mapper.pinch_reference is not None:
        paths["pinch_reference"] = mapper.pinch_reference.filename
        payload["camera_pinch_reference"] = mapper.pinch_reference.config
    payload["sha256"] = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in paths.items()}
    if result is not None and result.get("fingertips") is not None:
        d = result["fingertips"]
        payload["model_task"] = {
            "active_fingers": [name for name, gate in zip(d["opposition_fingers"], d["opposition_weights"]) if gate >= .8],
            "target_gap_m": d["target_gap_m"], "custom_gap_m": d["custom_gap_m"],
            "urdf_gap_m": d["solved_gap_m"], "vector_error_m": d["opposition_vector_error_m"],
            "model_target_reached": d["model_target_reached"],
            "closure_target_requested": d.get("closure_target_requested"),
            "model_closure_reached": d.get("model_closure_reached"),
            "at_joint_bounds": [name for name, angle, lo, hi in
                                zip(mapper.robot.active, result["u"], mapper.robot.lo, mapper.robot.hi)
                                if min(angle - lo, hi - angle) < 1e-4],
        }
    if can_channel is not None:
        try:
            import can
            from .diagnose_g20 import read_snapshot
            require_can_up(can_channel)
            time.sleep(1.0)
            with can.Bus(channel=can_channel, interface="socketcan") as bus:
                first = read_snapshot(bus)
                time.sleep(.15)
                second = read_snapshot(bus)
            payload["feedback_samples"] = [first, second]
            payload["seconds_since_last_position_command"] = (None if last_send_time is None else
                                                               time.monotonic() - last_send_time)
            if mapper.fingertip_geometry is None:
                from .fingertips import FingertipGeometry
                geometry = FingertipGeometry(mapper.robot, mapper.robot.urdf_path)
            else:
                geometry = mapper.fingertip_geometry
            payload["hardware_comparison"] = compare_feedback(calibration, last_command, [first, second], geometry)
        except (OSError, RuntimeError, ValueError, can.CanError) as exc:
            # Keep the observation even when feedback times out. Sending remains
            # paused, and missing feedback is never replaced with cached values.
            payload["feedback_error"] = f"{type(exc).__name__}: {exc}"
    folder = Path(output_directory or ROOT / "work/live_control_diagnostics")
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / f"opposition_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}.json"
    with filename.open("x") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return filename, payload
