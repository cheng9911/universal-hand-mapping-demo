"""Coherent 21-point filtering before decoding and fingertip constraints."""
import numpy as np
from .filtering import AdaptiveJointFilter


class LandmarkFilter:
    def __init__(self):
        # Metres, so beta differs from the joint-angle filter's radian gain.
        self.filter = AdaptiveJointFilter(min_cutoff=3., beta=80.)
        self.reset()

    def reset(self):
        self.filter.reset()
        self.previous = self.pending = self.timestamp = None
        self.rejected = 0

    def step(self, points, timestamp):
        points = np.asarray(points, dtype=float)
        if points.shape != (21, 3) or not np.isfinite(points).all() or not np.isfinite(timestamp):
            raise ValueError('Expected finite 21-point observation')
        if self.timestamp is not None and timestamp <= self.timestamp:
            raise ValueError('Landmark timestamps must increase')
        if self.timestamp is not None and timestamp - self.timestamp >= .25:
            self.reset()
        relative = points - points[0]
        width = np.linalg.norm(relative[5] - relative[17])
        if not .015 < width < .25:
            raise ValueError('Invalid palm width')
        held = False
        if self.previous is not None:
            dt = timestamp - self.timestamp
            threshold = max(.018, .35 * np.linalg.norm(self.previous[5]-self.previous[17])) + .15 * dt
            jump = np.max(np.linalg.norm(relative-self.previous, axis=1)) > threshold
            confirmed = (self.pending is not None and
                         np.max(np.linalg.norm(relative-self.pending, axis=1)) < threshold * .6)
            if jump and not confirmed:
                self.pending = relative.copy()
                self.rejected += 1
                held = True
                if self.rejected >= 3:
                    # Do not continually call an old held pose a valid track.
                    raise ValueError('Unstable landmarks: waiting for consistent observations')
                relative = self.previous.copy()
            else:
                self.pending = None
                self.rejected = 0
        self.previous = relative.copy()
        self.timestamp = float(timestamp)
        filtered = self.filter.step(relative.ravel(), timestamp).reshape(21, 3) + points[0]
        return filtered, {'spike_held': held, 'consecutive_holds': self.rejected,
                          'max_adjustment_m': float(np.max(np.linalg.norm(filtered-points, axis=1)))}
