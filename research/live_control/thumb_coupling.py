"""Read-only visual measurement of L20 thumb coupling discrepancies.

The independent IP coordinate exists only in this measurement display. It is
never passed to the live solver, SDK, or the single-channel angle fitter.
"""
import numpy as np


class ThumbIPMatchPreview:
    def __init__(self, robot, geometry):
        self.robot, self.geometry = robot, geometry
        self.names = [j['name'] for j in robot.joints]
        self.ip = self.names.index('thumb_ip')
        self.mcp = robot.active.index('thumb_mcp')
        self.limits = (float(robot.full_lo[self.ip]), float(robot.full_hi[self.ip]))
        # Compile a display-only full-coordinate FK; leave the robot's actual
        # coupling matrix and the original URDF completely untouched.
        self.forward = type(robot.forward)(robot.joints, robot.root,
                                           np.eye(len(self.names)), np.zeros(len(self.names)),
                                           robot.mapnames, geometry.markers)

    def pose(self, u, matched_ip_rad):
        u = np.asarray(u, dtype=float)
        # Bullet's GUI can return float32-rounded limits (1.22 becomes
        # 1.2200000286). Snap only sub-microradian roundoff to the exact URDF
        # boundary; meaningful out-of-range inputs must still be rejected.
        slider_value = matched_ip_rad
        tolerance = 1e-6
        if (u.shape != self.robot.lo.shape or not np.isfinite(u).all()
                or not np.isfinite(matched_ip_rad)
                or not self.limits[0]-tolerance <= matched_ip_rad <= self.limits[1]+tolerance):
            raise ValueError('Visual IP match requires finite coordinates within the L20 IP limits')
        matched_ip_rad = float(np.clip(matched_ip_rad, *self.limits))
        q = self.robot.A @ u + self.robot.b
        expected_ip = float(q[self.ip])
        q[self.ip] = matched_ip_rad
        points, full = self.forward(q)
        proximal, distal = points[15] - points[14], points[20] - points[15]
        angles = {
            'joint_rad': float(matched_ip_rad),
            'segment_signed_rad': self.geometry.thumb_segment_zero_rad + float(matched_ip_rad),
            'segment_unsigned_rad': float(np.arctan2(np.linalg.norm(np.cross(proximal, distal)),
                                                    proximal @ distal)),
        }
        match = {
            'thumb_mcp_rad': float(u[self.mcp]),
            'thumb_ip_rad': float(matched_ip_rad),
            'l20_expected_thumb_ip_rad': expected_ip,
            'thumb_ip_difference_rad': float(matched_ip_rad - expected_ip),
            'ip_slider_value_rad': float(slider_value),
            'ip_slider_roundoff_clipped': bool(slider_value != matched_ip_rad),
            'thumb_marker_angle_diagnostics': angles,
            'ip_at_display_limit': bool(min(matched_ip_rad-self.limits[0],
                                            self.limits[1]-matched_ip_rad) <= 1e-6),
        }
        return points, full, match
