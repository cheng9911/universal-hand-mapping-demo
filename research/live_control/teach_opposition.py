"""Teach one physical contact from a fresh P snapshot, using small SDK steps.

Without --send: inspect the snapshot only. With --send: starts paused; terminal
commands arm, CHANNEL DELTA, CONTACT, q. No automatic sweep or endpoint move.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from .hardware import G20Calibration, G20SDK, validate_command
from .mapping import ROOT
from .opposition_teaching import FINGERS, channels_for, fingerprint, validate_record


def prepare_snapshot(snapshot, finger, calibration):
    if snapshot.get('event') != 'opposition_snapshot':
        raise ValueError('Expected a P diagnostic snapshot')
    hashes = snapshot['sha256']
    if hashes['mapping'] != fingerprint(calibration.filename) or hashes['urdf'] != fingerprint(ROOT / 'left/linkerhand_l20_left.urdf'):
        raise ValueError('Snapshot mapping/URDF differs from current configuration')
    frame = snapshot['frame']
    if not frame.get('ik', {}).get('success') or frame.get('status') != 'OK':
        raise ValueError('Snapshot must contain a valid tracked IK result')
    if frame.get('fingertips', {}).get('thumb_angle_mode') != 'joint':
        raise ValueError('Capture a new snapshot in joint mode')
    if frame.get('opposition_teaching') is not None:
        raise ValueError('Capture an uncorrected baseline without --opposition-profile')
    k = frame['fingertips']['opposition_fingers'].index(finger)
    task = snapshot.get('model_task', {})
    if finger not in task.get('active_fingers', []) or not task.get('model_target_reached', [False]*4)[k]:
        raise ValueError('First obtain a valid URDF contact for this finger, then press P')
    if task['target_gap_m'][k] > .004 or task['urdf_gap_m'][k] > .004:
        raise ValueError('Model fingertips are not within 4 mm; establish the camera contact reference first')
    base = validate_command(frame['sdk_command_filtered'])
    sent = validate_command(snapshot['last_position_command'])
    if max(abs(x-y) for x, y in zip(base, sent)) > 5:
        raise ValueError('Model target differs from last sent pose; hold still and capture P again')
    source = {key: frame[key] for key in ('source', 'landmark_space', 'camera', 'input_mirrored')}
    return base, {key: hashes.get(key) for key in ('mapping', 'model', 'pinch_reference', 'urdf')}, source


def next_step(command, anchor, finger, channel, delta):
    if channel not in channels_for(finger) or not isinstance(delta, int) or not 1 <= abs(delta) <= 4:
        raise ValueError('Choose a displayed channel and an integer step -4..-1 or 1..4')
    result = validate_command(command)
    value = result[channel] + delta
    if not 0 <= value <= 255:
        raise ValueError('SDK endpoint reached; no further command sent. Check base alignment/mechanics.')
    result[channel] = value
    return result


def check_feedback(command, sample):
    if sample['nonzero_faults']:
        raise ValueError(f"Fault feedback: {sample['nonzero_faults']}")
    error = max(abs(x-y) for x, y in zip(command, sample['position']))
    if error > 5:
        raise ValueError(f'Feedback differs from target by {error} units. Wait/inspect before further movement.')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, help='Default: newest P snapshot')
    p.add_argument('--finger', choices=FINGERS, required=True)
    p.add_argument('--mapping', type=Path, default=ROOT/'configs/g20_left_live.yaml')
    p.add_argument('--output', type=Path, required=True, help='New profile; never overwritten')
    p.add_argument('--merge', type=Path, help='Existing profile to extend; output must be a new file')
    p.add_argument('--can', default='can0')
    p.add_argument('--sdk-root', default='/home/franka/linker_hand_python_sdk')
    p.add_argument('--send', action='store_true')
    a = p.parse_args(argv)
    if a.output.exists():
        raise ValueError('Output exists; select a new filename')
    path = a.snapshot
    if path is None:
        paths = list((ROOT/'work/live_control_diagnostics').glob('opposition_*.json'))
        if not paths:
            raise ValueError('No P snapshot found')
        path = max(paths, key=lambda f: f.stat().st_mtime_ns)
    snapshot = json.loads(path.read_text())
    cal = G20Calibration(a.mapping)
    try:
        base, binding, source = prepare_snapshot(snapshot, a.finger, cal)
    except KeyError as exc:
        raise ValueError(f'Old/incomplete snapshot ({exc}); restart current run.py and press P again') from exc
    profile = {'schema': 'local_opposition_v1', 'bindings': binding, 'source': source, 'contacts': []}
    if a.merge:
        from .opposition_teaching import OppositionTeaching
        profile = OppositionTeaching(a.merge, binding, source).config
        if any(r['finger'] == a.finger for r in profile['contacts']):
            raise ValueError('This finger is already taught; use a new profile to replace it')
    allowed = channels_for(a.finger)
    print(f'Snapshot: {path}\nFinger: {a.finger}; editable channels: {allowed}\nBaseline: {base}', flush=True)
    print('15 = thumb distal driver. L20 table: smaller value requests more bending.', flush=True)
    if not a.send:
        print('INSPECT ONLY: no CAN opened. Add --send for operator-controlled small steps.')
        return
    # The old camera process may predate the SDK ownership lock. Require it to
    # exit as well; two controllers would invalidate the fixed-pose experiment.
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = proc.read_bytes().split(b'\0')
        except (OSError, PermissionError):
            continue
        if b'live_control.run' in args and b'--send' in args:
            raise ValueError('Exit the camera controller with Q after P before teaching')
    cal.require_usable()
    import can
    from .diagnose_g20 import read_snapshot
    sdk = None
    armed = False
    command = base.copy()
    history = []
    log = a.output.with_suffix('.session.jsonl')
    log.parent.mkdir(parents=True, exist_ok=True)
    recording = log.open('x')
    def write_event(event):
        recording.write(json.dumps({'time_utc': datetime.now(timezone.utc).isoformat(), **event}, allow_nan=False) + '\n')
        recording.flush()
    write_event({'event': 'session', 'snapshot': str(path), 'finger': a.finger, 'anchor': base})
    try:
        sdk = G20SDK(a.sdk_root, a.can)
        with can.Bus(channel=a.can, interface='socketcan') as bus:
            print('Close the camera controller after P. Starts PAUSED; no automatic movement.\n'
                  'arm = check fresh feedback; 15 -2 = bend thumb by 2 units; 15 2 = reverse.\n'
                  'Use the other displayed channels only if alignment needs adjustment.\n'
                  'CONTACT = confirm visible physical contact and save; q = exit holding current pose.\n'
                  'No speed/torque changes. Each movement requires a separate entered command.', flush=True)
            while True:
                line = input('teach> ').strip()
                if line.lower() in ('q', 'quit'):
                    break
                try:
                    if line == 'arm':
                        sample = read_snapshot(bus)
                        check_feedback(command, sample)
                        history.append({'action': 'arm', 'feedback': sample})
                        write_event(history[-1])
                        armed = True
                        print('ARMED. Pose matches snapshot within 5 units; enter one small step.')
                    elif line == 'CONTACT':
                        if not armed:
                            raise ValueError('Enter arm first')
                        first = read_snapshot(bus)
                        time.sleep(.15)
                        second = read_snapshot(bus)
                        check_feedback(command, first)
                        check_feedback(command, second)
                        if max(abs(x-y) for x,y in zip(first['position'], second['position'])) > 2:
                            raise ValueError('Feedback is moving; hold the pose before confirming contact')
                        record = {'finger': a.finger, 'anchor_command': base, 'taught_command': command,
                                  'physical_contact_confirmed': True,
                                  'confirmation': 'operator_entered_CONTACT_not_sensor_detected',
                                  'snapshot': str(path.resolve()), 'snapshot_sha256': fingerprint(path),
                                  'created_at_utc': datetime.now(timezone.utc).isoformat(),
                                  'feedback': [first, second], 'step_history': history}
                        validate_record(record)
                        profile['contacts'].append(record)
                        a.output.parent.mkdir(parents=True, exist_ok=True)
                        with a.output.open('x') as stream:
                            json.dump(profile, stream, indent=2, allow_nan=False)
                            stream.write('\n')
                        print(f'Saved confirmed local contact: {a.output}')
                        break
                    else:
                        if not armed:
                            raise ValueError('Enter arm first; no position has been sent')
                        fields = line.split()
                        if len(fields) != 2:
                            raise ValueError('Use CHANNEL DELTA, e.g. 15 -2')
                        proposed = next_step(command, base, a.finger, int(fields[0]), int(fields[1]))
                        before = read_snapshot(bus)
                        check_feedback(command, before)
                        sdk.send(proposed)
                        command = proposed
                        time.sleep(.25)
                        after = read_snapshot(bus)
                        history.append({'action': line, 'command': command.copy(), 'feedback': after})
                        write_event(history[-1])
                        print(f'Thumb commands [0,5,10,15]: {[command[i] for i in (0,5,10,15)]}; '
                              f'feedback: {[after["position"][i] for i in (0,5,10,15)]}')
                        check_feedback(command, after)
                except ValueError as exc:
                    armed = False
                    write_event({'event': 'paused', 'reason': str(exc), 'command': command})
                    print(f'PAUSED: {exc}. No automatic recovery; arm rechecks current feedback.', flush=True)
    finally:
        write_event({'event': 'exit', 'last_command': command})
        recording.close()
        if sdk:
            sdk.close()


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc))
