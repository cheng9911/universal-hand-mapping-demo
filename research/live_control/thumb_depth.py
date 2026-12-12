"""Independent world four-finger output and depth-assisted thumb output."""
import numpy as np

from .mapping import MotionMapper, MEDIAPIPE_TO_16, canonicalize


class ThumbDepthMapper(MotionMapper):
    """Same checkpoints/IK; merge actuators, retaining all four world fingers.

    Separate solver/filter state prevents a shared MLP or opposition residual
    from letting depth changes modify the other four fingers' commands.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.thumb_mapper = MotionMapper(*args, **kwargs)
        self.thumb_indices = np.array([i for i,n in enumerate(self.robot.active) if n.startswith('thumb')])
        self.held_thumb = None
        self.previous_output = self.previous_output_time = None

    def prepare_fingertips(self):
        super().prepare_fingertips()
        self.thumb_mapper.prepare_fingertips()

    def reset_observation(self):
        super().reset_observation()
        if hasattr(self,'thumb_mapper'):
            self.thumb_mapper.reset_observation()
        self.previous_output_time = None

    def seed_robot(self, joint_angles):
        super().seed_robot(joint_angles)
        self.thumb_mapper.seed_robot(joint_angles)
        self.held_thumb = self.previous_u[self.thumb_indices].copy()
        self.previous_output = self.previous_u.copy()

    def map(self, points_m, timestamp, thumb_points_m=None):
        observed = np.asarray(points_m,dtype=float)
        if observed.shape != (21,3):
            raise ValueError('Thumb-depth mode requires world21 observations')
        hybrid = None
        if thumb_points_m is not None:
            hybrid = np.asarray(thumb_points_m,dtype=float)
            if hybrid.shape != (21,3) or not np.isfinite(hybrid).all():
                raise ValueError('Expected finite aligned thumb-depth21 observations')
            if not np.array_equal(hybrid[np.r_[0,5:21]],observed[np.r_[0,5:21]]):
                raise ValueError('Thumb-depth observation changed a non-thumb world point')
        # This is exactly the normal world branch, including its own state.
        world = super().map(observed,timestamp)
        world_ok = world['ik']['success'] and not world['ik']['fallback']
        world_ok &= world['stabilization']['full_limit_violation_rad'] < 1e-9
        secondary = None
        reason = 'thumb_depth_unavailable'
        if world_ok and thumb_points_m is not None:
            try:
                secondary = self.thumb_mapper.map(hybrid,timestamp)
                good = secondary['ik']['success'] and not secondary['ik']['fallback']
                good &= secondary['stabilization']['full_limit_violation_rad'] < 1e-9
                reason = 'depth' if good else 'thumb_ik_rejected'
            except ValueError as exc:
                reason = str(exc)
        good = reason == 'depth'
        u = world['u'].copy()
        raw = np.array([world['joint_angles_rad_raw'][n] for n in self.robot.active])
        target = world['target_robot_m'].copy()
        if good:
            u[self.thumb_indices] = secondary['u'][self.thumb_indices]
            raw[self.thumb_indices] = [secondary['joint_angles_rad_raw'][self.robot.active[i]] for i in self.thumb_indices]
            target[13:16] = secondary['target_robot_m'][13:16]
        else:
            # Before arming, show a feasible rest thumb. Arming always replaces
            # this with fresh feedback through seed_robot(), before any send.
            held = (np.clip(np.zeros(len(u)),self.robot.lo,self.robot.hi)[self.thumb_indices]
                    if self.held_thumb is None else self.held_thumb)
            u[self.thumb_indices] = raw[self.thumb_indices] = held
        if self.response == 'bounded' and self.previous_output_time is not None:
            dt=min(timestamp-self.previous_output_time,.1)
            if dt <= 0:raise ValueError('Output timestamps must increase')
            lo=np.maximum(self.robot.lo,self.previous_output-self.robot.velocity*dt)
            hi=np.minimum(self.robot.hi,self.previous_output+self.robot.velocity*dt)
            u[self.thumb_indices]=np.clip(u[self.thumb_indices],lo[self.thumb_indices],hi[self.thumb_indices])
            raw[self.thumb_indices]=np.clip(raw[self.thumb_indices],lo[self.thumb_indices],hi[self.thumb_indices])
        points,q = self.robot.forward(u)
        violation=float(max(0,np.max(self.robot.full_lo-q),np.max(q-self.robot.full_hi)))
        if not good:
            target[13:16]=points[13:16]
            # Recovery uses the held pose and a fresh nominal frame interval,
            # rather than advancing the thumb across a depth-hole time gap.
            self.thumb_mapper.seed_robot(dict(zip(self.robot.active,map(float,u))))
        result=dict(world)
        result.update(u=u,q_full=q,robot_points_m=points,target_robot_m=target,
            joint_angles_rad=dict(zip(self.robot.active,map(float,u))),
            joint_angles_rad_raw=dict(zip(self.robot.active,map(float,raw))),
            world_target_robot_m=world['target_robot_m'],
            thumb_depth_mapping=dict(state='depth' if good else 'held',reason=reason,
                four_fingers_source='mediapipe_world',thumb_source='depth' if good else 'last_valid_target_or_feedback',
                thumb_ik=None if secondary is None else secondary['ik']))
        if secondary is not None:
            result['thumb_depth_canonical_m']=secondary['canonical_m']
            result['thumb_depth_decoded_m']=secondary['decoded_m']
        status=dict(world['ik'])
        status.pop('objective_norm_m',None) # no single joint optimization after merging
        status.update(full_limit_violation_rad=violation,
            success=bool(world_ok and violation<1e-9),
            tracking_mpjpe_mm=float(np.linalg.norm(points-target,axis=-1).mean()*1000),
            solve_policy='world four fingers + independent depth thumb, FK recomputed')
        result['ik']=status
        result['stabilization']=dict(world['stabilization'],full_limit_violation_rad=violation,
            max_adjustment_rad=float(np.max(abs(u-raw))),tracking_mpjpe_mm=status['tracking_mpjpe_mm'])
        if self.use_fingertips:
            robot21,_=self.fingertip_geometry.forward(u)
            _,basis=canonicalize(observed[MEDIAPIPE_TO_16])
            source=thumb_points_m if good else observed
            distal=self.fingertip_geometry.observe(source,basis,self.decoder.robot_basis,target,
                reference=self.pinch_reference,thumb_angle_mode=self.thumb_angle_mode)
            target21=world['target_robot21_m'].copy();target21[:16]=target
            target21[20]=(secondary['target_robot21_m'][20] if good else robot21[20])
            result.update(target_robot21_m=target21,robot_points21_m=robot21,
                fingertips=distal.diagnostics(u,robot21))
            result['fingertips']['thumb_depth_held']=not good
        if status['success']:
            self.held_thumb=u[self.thumb_indices].copy()
            self.previous_output=u.copy()
            self.previous_output_time=timestamp
        return result
