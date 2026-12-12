"""Adaptive angle filtering and SDK-position hysteresis; no hardware access.

The angle filter follows the 1 Euro speed-dependent cutoff equations:
https://gery.casiez.net/1euro/
"""
import numpy as np

from .hardware import validate_command


class AdaptiveJointFilter:
    """Filter independent joint angles in radians using observation timestamps."""
    def __init__(self, min_cutoff=1.5, beta=4.0, derivative_cutoff=1.0):
        parameters = np.asarray([min_cutoff, beta, derivative_cutoff], dtype=float)
        if not np.isfinite(parameters).all() or min_cutoff <= 0 or beta < 0 or derivative_cutoff <= 0:
            raise ValueError("Joint filter requires finite positive cutoffs and nonnegative beta")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.derivative_cutoff = float(derivative_cutoff)
        self.reset()

    def reset(self):
        self.value = self.derivative = self.timestamp = None

    @staticmethod
    def alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))

    def step(self, angles, timestamp):
        angles = np.asarray(angles, dtype=float)
        if angles.ndim != 1 or not angles.size or not np.isfinite(angles).all() or not np.isfinite(timestamp):
            raise ValueError("Expected finite joint angles and timestamp")
        dt = None if self.timestamp is None else timestamp - self.timestamp
        if dt is not None and (dt <= 0 or angles.shape != self.value.shape):
            raise ValueError("Joint filter needs increasing timestamps and a fixed joint count")
        if dt is None or dt >= .25:
            # Reacquisition starts from the new valid pose, without drifting
            # from a stale observation or ramping from measured motor feedback.
            self.value = angles.copy()
            self.derivative = np.zeros_like(angles)
        else:
            velocity = (angles - self.value) / dt
            self.derivative += self.alpha(self.derivative_cutoff, dt) * (velocity - self.derivative)
            cutoff = self.min_cutoff + self.beta * np.abs(self.derivative)
            self.value += self.alpha(cutoff, dt) * (angles - self.value)
        self.timestamp = float(timestamp)
        return self.value.copy()


class CommandDeadband:
    """Hold each channel until it differs from its last output by > units.

    Compare with the last output, so slow intentional motion accumulates and
    eventually passes through. This is a position tolerance, not a speed cap.
    """
    def __init__(self, units=2):
        if not np.isfinite(units) or units != int(units) or not 0 <= units < 255:
            raise ValueError("Command deadband must be an integer within 0..254")
        self.units = int(units)
        self.reset()

    def reset(self):
        self.previous = None

    def step(self, command, exact_channels=()):
        current = np.array(validate_command(command), dtype=int)
        exact_channels = list(exact_channels)
        if any(not isinstance(i, (int, np.integer)) or i < 0 or i >= 20 or 11 <= i <= 14 for i in exact_channels):
            raise ValueError("Exact channels must be active SDK channel indices")
        if self.previous is not None:
            hold = np.abs(current - self.previous) <= self.units
            # A fully settled, physically taught contact must reach its exact
            # endpoint; a permanent 1-2 unit deadband error can leave a gap.
            hold[exact_channels] = False
            current = np.where(hold, self.previous, current)
        self.previous = current.copy()
        return validate_command(current)
