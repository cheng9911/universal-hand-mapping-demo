"""Read G20 feedback/faults, optionally display its L20-table reconstruction. No motion commands."""
import argparse
from datetime import datetime, timezone
import json
import time

import numpy as np

from .hardware import G20Calibration, G20_JOINTS, require_can_up
from .mapping import ROOT, EDGES, MotionMapper


# Each row is [roll/yaw, reserved/roll, root, reserved, reserved, tip].
# The thumb uses column 0 for yaw and column 1 for roll in this G20 SDK.
ACTIVE_SLOTS = [(0, 2), (1, 2), (2, 2), (3, 2), (4, 2),
                (0, 1), (1, 0), (2, 0), (3, 0), (4, 0),
                (0, 0), None, None, None, None,
                (0, 5), (1, 5), (2, 5), (3, 5), (4, 5)]
READ_GROUPS = {"position": 0x41, "speed": 0x49, "torque": 0x51, "fault": 0x59}


def read_group(bus, group, timeout=0.5):
    """Only allow named one-byte read requests; wait for all five responses."""
    import can
    first = READ_GROUPS[group]
    # Discard queued replies from previous cycles before making fresh requests.
    for _ in range(4096):
        if bus.recv(timeout=0) is None:
            break
    else:
        raise RuntimeError("CAN receive queue stayed busy; cannot obtain a fresh diagnostic sample")
    requested_at = time.time()
    for prop in range(first, first + 5):
        bus.send(can.Message(arbitration_id=0x28, is_extended_id=False, data=[prop]))
        time.sleep(0.003)
    rows = {}
    deadline = time.monotonic() + timeout
    while len(rows) < 5 and time.monotonic() < deadline:
        msg = bus.recv(timeout=min(0.02, max(deadline - time.monotonic(), 0)))
        if (msg is not None and msg.arbitration_id == 0x28 and not msg.is_extended_id
                and not msg.is_error_frame and not msg.is_remote_frame
                and msg.timestamp >= requested_at and len(msg.data) == 7
                and first <= msg.data[0] < first + 5):
            rows[msg.data[0] - first] = list(msg.data[1:])
    if len(rows) != 5:
        raise RuntimeError(f"Incomplete fresh G20 {group} feedback: {len(rows)}/5 fingers")
    reserved = 255 if group == "position" else 0
    return [reserved if slot is None else rows[slot[0]][slot[1]] for slot in ACTIVE_SLOTS]


def read_snapshot(bus):
    values = {name: read_group(bus, name) for name in READ_GROUPS}
    values["nonzero_faults"] = [
        {"channel": i, "joint": joint, "code": code, "hex": f"0x{code:02X}"}
        for i, (joint, code) in enumerate(zip(G20_JOINTS, values["fault"])) if joint and code]
    values["queried_at_utc"] = datetime.now(timezone.utc).isoformat()
    values["position_commands_sent"] = 0
    return values


def feedback_pose(robot, calibration, values):
    angles = calibration.inverse(values)
    u = np.array([angles[name] for name in robot.active])
    # Preserve table-derived values outside URDF limits: clipping would conceal
    # the very zero/range disagreement this diagnostic is meant to reveal.
    points, q = robot.forward(u)
    violation = float(max(np.max(robot.full_lo - q), np.max(q - robot.full_hi), 0))
    outside=[c['joint'] for c in calibration.channels if c['joint'] and 'urdf_valid_range' in c
             and not c['urdf_valid_range'][0]-1e-9 <= angles[c['joint']] <= c['urdf_valid_range'][1]+1e-9]
    return {"q_full": q, "target_robot_m": points, "joint_angles_rad": angles,
            "urdf_limit_violation_rad": violation, 'outside_calibrated_interval': outside}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--can", default="can0")
    parser.add_argument("--mapping", default=ROOT / "configs/g20_left_live.yaml")
    parser.add_argument("--show", action="store_true", help="Display feedback reconstructed with the chosen L20 table")
    parser.add_argument("--samples", type=int, default=0, help="0: one sample, or continuous with --show")
    parser.add_argument("--record", type=str, help="New JSONL file, never overwrite")
    args = parser.parse_args(argv)
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    require_can_up(args.can)
    import can
    cal = G20Calibration(args.mapping)
    robot = MotionMapper(**cal.runtime_paths()).robot
    scene = recording = None
    try:
        if args.record:
            recording = open(args.record, "x")
        if args.show:
            from .urdf_view import URDFScene
            scene = URDFScene(robot.urdf_path,
                              [j["name"] for j in robot.joints], EDGES, gui=True)
        count = 0
        limit = args.samples or (0 if args.show else 1)
        with can.Bus(channel=args.can, interface="socketcan") as bus:
            while not limit or count < limit:
                if scene and not scene.connected():
                    break
                start = time.monotonic()
                snapshot = read_snapshot(bus)
                pose = feedback_pose(robot, cal, snapshot["position"])
                snapshot.update(joint_angles_rad_from_table=pose["joint_angles_rad"],
                                urdf=str(robot.urdf_path), mapping=str(cal.filename),
                                urdf_limit_violation_rad=pose["urdf_limit_violation_rad"],
                                outside_calibrated_interval=pose['outside_calibrated_interval'])
                print(json.dumps(snapshot, allow_nan=False), flush=True)
                if recording:
                    recording.write(json.dumps(snapshot, allow_nan=False) + "\n")
                    recording.flush()
                if scene:
                    codes = ", ".join(str(f["channel"]) for f in snapshot["nonzero_faults"])
                    status = f"Fault channels: {codes}" if codes else "No nonzero fault values"
                    scene.update(pose["q_full"], pose["target_robot_m"], status, "FEEDBACK / L20 TABLE", 0,
                                 title='G20 feedback reconstructed with L20 table')
                    keys = scene.handle_keys()
                    if not scene.connected() or keys.get(ord("q"), 0) & scene.p.KEY_WAS_TRIGGERED:
                        break
                count += 1
                if not limit or count < limit:
                    time.sleep(max(0, 0.5 - (time.monotonic() - start)))
    finally:
        if scene is not None:
            scene.close()
        if recording:
            recording.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
