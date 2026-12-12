"""Local, operator-confirmed contact poses in SDK units; not joint calibration.

Only a taught finger and its thumb are corrected, near the recorded model pose.
The L20 table and URDF remain unchanged. No hardware is accessed here.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from .hardware import validate_command

FINGERS = ('index', 'middle', 'ring', 'pinky')
THUMB = (0, 5, 10, 15)


def channels_for(finger):
    k = FINGERS.index(finger)
    return list(THUMB) + [1 + k, 6 + k, 16 + k]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bindings(mapping, model, pinch_reference, urdf):
    return {name: None if path is None else fingerprint(path) for name, path in
            [('mapping', mapping), ('model', model), ('pinch_reference', pinch_reference), ('urdf', urdf)]}


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3. - 2. * x)


def validate_record(record):
    if record.get('finger') not in FINGERS or record.get('physical_contact_confirmed') is not True:
        raise ValueError('Contact record requires an explicitly confirmed finger')
    anchor = np.array(validate_command(record['anchor_command']), dtype=float)
    taught = np.array(validate_command(record['taught_command']), dtype=float)
    allowed = channels_for(record['finger'])
    other = [i for i in range(20) if i not in allowed]
    if not np.array_equal(anchor[other], taught[other]):
        raise ValueError('A contact record may only change the thumb and selected finger')
    return anchor, taught, allowed


class OppositionTeaching:
    def __init__(self, filename, expected_bindings, source):
        self.filename = Path(filename)
        self.config = json.loads(self.filename.read_text())
        if self.config.get('schema') != 'local_opposition_v1':
            raise ValueError('Unknown opposition teaching schema')
        if self.config.get('bindings') != expected_bindings or self.config.get('source') != source:
            raise ValueError('Taught contact model/mapping/camera reference or source has changed; teach again')
        self.records = self.config.get('contacts', [])
        if not self.records or len({r['finger'] for r in self.records}) != len(self.records):
            raise ValueError('Require one confirmed record per taught finger')
        self.poses = [validate_record(r) for r in self.records]
        self.reset()

    def reset(self):
        self.correction = np.zeros(20)
        self.timestamp = None

    def step(self, command, fingertips, timestamp):
        base = np.array(validate_command(command), dtype=float)
        if not np.isfinite(timestamp) or (self.timestamp is not None and timestamp <= self.timestamp):
            raise ValueError('Teaching timestamps must be finite and increasing')
        desired = np.zeros(20)
        candidates = []
        contact_indices = []
        if fingertips is not None:
            weights = dict(zip(fingertips['opposition_fingers'], fingertips['opposition_weights']))
            # Only the unambiguous closest pair may activate. Never add several
            # thumb corrections or average two mutually incompatible contacts.
            ordered = sorted(((float(v), k) for k, v in weights.items()), reverse=True)
            if len(ordered) != 4 or not np.isfinite([v for v, _ in ordered]).all():
                raise ValueError('Expected four finite opposition weights')
            winner = ordered[0][1] if ordered[0][0] - ordered[1][0] >= .15 else None
            for record, (anchor, taught, indices) in zip(self.records, self.poses):
                finger = record['finger']
                distance = float(np.max(np.abs(base[indices] - anchor[indices])))
                gate = (float(smoothstep((weights.get(finger, 0) - .65) / .30)) *
                        float(1 - smoothstep((distance - 12.) / 28.))) if finger == winner else 0.
                candidates.append({'finger': finger, 'weight': gate, 'distance_units': distance})
                if gate:
                    # At confirmed contact hold the taught pose: this also
                    # suppresses static IK jitter without slowing free motion.
                    desired[indices] = gate * (taught[indices] - base[indices])
                    if gate == 1:
                        contact_indices = indices
        dt = 1 / 30 if self.timestamp is None else min(timestamp - self.timestamp, .1)
        self.correction += np.clip(desired - self.correction, -80 * dt, 80 * dt)
        self.timestamp = float(timestamp)
        output = np.rint(np.clip(base + self.correction, 0, 255)).astype(int)
        exact = (contact_indices if contact_indices and
                 np.allclose(self.correction[contact_indices], desired[contact_indices], atol=1e-9) else [])
        return validate_command(output), {'candidates': candidates,
                                          'correction_units': self.correction.tolist(),
                                          'exact_contact_channels': exact,
                                          'basis': 'operator_confirmed_local_contact_not_URDF_angles'}
