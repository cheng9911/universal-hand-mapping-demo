"""Fit per-joint scale and zero from independent angle/feedback pairs; no automatic motion."""
import argparse
import copy
import csv
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .hardware import G20Calibration, G20_JOINTS, require_can_up
from .diagnose_g20 import read_snapshot
from .joint_audit import sha256
from .mapping import ROOT, MotionMapper


METHODS = ('goniometer', 'optical_marker', 'urdf_visual_match')


def fit_joint(channel, samples, limits, max_error_rad):
    """Angles must be measured independently; table inversion is only for y."""
    fields={'split','pose_id','method','urdf_rad','command'}
    if any(not fields.issubset(s) or s['split'] not in ('train','validation') or not str(s['pose_id']).strip() for s in samples):
        raise ValueError('each observation needs a nonempty pose_id, method, angle, command, and train/validation split')
    train = [s for s in samples if s['split'] == 'train']
    test = [s for s in samples if s['split'] == 'validation']
    if len(train) < 3 or len(test) < 2:
        raise ValueError('need >=3 train and >=2 independent validation observations')
    if {s['pose_id'] for s in train} & {s['pose_id'] for s in test}:
        raise ValueError('train and validation pose_id overlap')
    if any(s['method'] not in METHODS for s in samples):
        raise ValueError('independent measurement method is required; SDK-derived angles are not measurements')
    q = np.array([float(s['urdf_rad']) for s in samples])
    commands = np.array([float(s['command']) for s in samples])
    if (not np.isfinite(q).all() or not np.isfinite(commands).all()
            or np.any(commands != np.rint(commands)) or np.any(commands < 0) or np.any(commands > 255)
            or np.any(q < limits[0] - 1e-8) or np.any(q > limits[1] + 1e-8)):
        raise ValueError('invalid command or independently measured angle outside the URDF coupled limits')
    # End-stop samples can be saturated and cannot identify a gain reliably.
    if np.any((commands <= 1) | (commands >= 254)):
        raise ValueError('saturated feedback endpoints are not valid affine calibration observations')
    x = np.array([float(s['urdf_rad']) for s in train])
    if len(np.unique(x)) < 3 or np.ptp(x) < .05:
        raise ValueError('need >=3 distinct training angles spanning at least 0.05 rad')
    xt = np.array([float(s['urdf_rad']) for s in test])
    if len(np.unique(xt)) < 2 or np.min(xt) < min(x) or np.max(xt) > max(x):
        raise ValueError('validation requires distinct angles within the measured training interval')
    if any(np.isclose(v, x, atol=1e-8, rtol=0).any() for v in xt):
        raise ValueError('validation must include new angles, not repeated training angles')
    c = np.asarray(channel['commands'], dtype=float)
    a = np.asarray(channel['radians'], dtype=float)
    if c[0] > c[-1]:
        c, a = c[::-1], a[::-1]
    def sdk_angle(rows):
        return np.interp([float(s['command']) for s in rows], c, a)
    design = np.column_stack([x, np.ones(len(x))])
    scale, offset = np.linalg.lstsq(design, sdk_angle(train), rcond=None)[0]
    if abs(scale) < 1e-4:
        raise ValueError('unidentifiable gain: feedback did not change with independent angle')
    errors = (sdk_angle(test) - (scale * xt + offset)) / abs(scale)
    rmse, peak = float(np.sqrt(np.mean(errors**2))), float(np.max(np.abs(errors)))
    if peak > max_error_rad:
        raise ValueError(f'held-out error {peak:.6f} rad exceeds {max_error_rad:.6f}; affine model rejected')
    return dict(scale=float(scale), offset_rad=float(offset), valid_range=[float(min(x)), float(max(x))],
                validation_rmse_rad=rmse, validation_max_rad=peak, train_count=len(train), validation_count=len(test),
                methods=sorted({s['method'] for s in samples}),
                physical_accuracy_claim='visual_alignment_only' if any(s['method']=='urdf_visual_match' for s in samples) else 'independent_angle_measurements')


def fit_profile(base, samples, max_error_rad=.035):
    if any(s.get('record_type', 'joint_angle_observation') != 'joint_angle_observation' for s in samples):
        raise ValueError('Thumb coupling visual matches are separate kinematic evidence; do not fit them as SDK joint angles')
    robot = MotionMapper().robot
    cfg = copy.deepcopy(base.config)
    results = {}
    for channel in cfg['channels']:
        name = channel['joint']
        if name is None:
            continue
        rows = [s for s in samples if s['joint']==name]
        if not rows:
            results[name] = dict(status='unmeasured')
            continue
        i = robot.active.index(name)
        try:
            result = fit_joint(channel, rows, [robot.lo[i], robot.hi[i]], max_error_rad)
        except ValueError as exc:
            results[name] = dict(status='rejected', reason=str(exc))
            continue
        channel.pop('urdf_sign', None)
        channel['urdf_scale'] = result['scale']
        channel['urdf_offset_rad'] = result['offset_rad']
        channel['urdf_valid_range'] = result['valid_range']
        channel['calibration_evidence'] = result
        results[name] = dict(status='fitted_and_validated', **result)
    if any(s['joint'] not in G20_JOINTS for s in samples):
        raise ValueError('unknown joint in samples')
    fitted = sum(v['status']=='fitted_and_validated' for v in results.values())
    cfg['joint_calibration'] = dict(fitted_joint_count=fitted, total=16, status='partial' if fitted<16 else 'sample_validated',
                                    validation_error_limit_rad=max_error_rad, results=results)
    cfg['model_bindings'] = dict(urdf_sha256=sha256(ROOT/'left/linkerhand_l20_left.urdf'),
                                 sdk_table_sha256=sha256(cfg['source']))
    # Do not relabel assumed channels as measured just because one joint fits.
    if fitted == 16 and all(v['physical_accuracy_claim']=='independent_angle_measurements' for v in results.values()):
        cfg['calibration_status'] = 'measured_on_this_hand'
    return cfg


def initial_pose_from_snapshot(robot, calibration, filename):
    """A table-derived display seed, explicitly not independent angle evidence."""
    filename = Path(filename)
    data = json.loads(filename.read_text())
    bindings = data.get('sha256', {})
    if bindings.get('urdf') != sha256(ROOT / 'left/linkerhand_l20_left.urdf'):
        raise ValueError('initial snapshot belongs to a different or unspecified URDF')
    if bindings.get('mapping') != sha256(calibration.filename):
        raise ValueError('initial snapshot uses a different SDK mapping; select its --mapping')
    snapshots = data.get('feedback_samples', [])
    if not snapshots:
        raise ValueError('initial snapshot has no fresh feedback samples')
    angles = calibration.inverse(snapshots[-1]['position'])
    original = np.array([angles[name] for name in robot.active])
    u = np.clip(original, robot.lo, robot.hi)
    return u, {'snapshot': str(filename.resolve()), 'snapshot_sha256': sha256(filename),
               'seed_is_independent_angle_measurement': False,
               'seed_source': 'SDK_table_inverse_for_display_only',
               'clipped_seed_joints': [n for n, a, b in zip(robot.active, original, u) if a != b]}


def guide(args):
    """User matches this project's URDF to the real hand; query feedback only."""
    import can
    from .urdf_view import URDFScene
    from .mapping import EDGES
    robot=MotionMapper().robot
    calibration = G20Calibration(args.mapping)
    initial = np.clip(np.zeros(len(robot.active)), robot.lo, robot.hi)
    seed_info = None
    if args.initial_snapshot:
        initial, seed_info = initial_pose_from_snapshot(robot, calibration, args.initial_snapshot)
    if args.from_feedback:
        try:
            require_can_up(args.can)
            with can.Bus(channel=args.can, interface='socketcan') as seed_bus:
                seed = read_snapshot(seed_bus)
            angles = calibration.inverse(seed['position'])
            original = np.array([angles[name] for name in robot.active])
            initial = np.clip(original, robot.lo, robot.hi)
            seed_info = {'seed_is_independent_angle_measurement': False,
                         'seed_source': 'fresh_SDK_table_inverse_for_display_only', 'feedback': seed,
                         'clipped_seed_joints': [n for n,a,b in zip(robot.active,original,initial) if a != b]}
        except (OSError, RuntimeError, can.CanError) as exc:
            print(f'Initial feedback unavailable: {exc}. Display starts at reference pose; capture disabled until fresh feedback.',flush=True)
    from .fingertips import FingertipGeometry
    geometry = FingertipGeometry(robot, ROOT / 'left')
    ip_match_mode = getattr(args, 'thumb_ip_match', False)
    ip_preview = None
    if ip_match_mode:
        from .thumb_coupling import ThumbIPMatchPreview
        ip_preview = ThumbIPMatchPreview(robot, geometry)
    scene=bus=None
    args.output.parent.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    try:
        scene=URDFScene(ROOT/'left/linkerhand_l20_left.urdf',[j['name'] for j in robot.joints],EDGES,
                        gui=True,window_size=(1280,800))
        p, client=scene.p, scene.client
        p.configureDebugVisualizer(p.COV_ENABLE_GUI,1,physicsClientId=client)
        for flag in (p.COV_ENABLE_RGB_BUFFER_PREVIEW,p.COV_ENABLE_DEPTH_BUFFER_PREVIEW,p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW):
            p.configureDebugVisualizer(flag,0,physicsClientId=client)
        names=[n for n in G20_JOINTS if n and (not args.thumb_only or n.startswith('thumb_'))]
        selected=None if ip_match_mode else p.addUserDebugParameter(
            f'Capture joint ordinal (0..{len(names)-1})',0,len(names)-1,
            names.index(args.joint) if args.joint else 0,physicsClientId=client)
        slider_indices=[i for i, name in enumerate(robot.active) if not args.thumb_only or name.startswith('thumb_')]
        sliders=[p.addUserDebugParameter(robot.active[i],float(robot.lo[i]),float(robot.hi[i]),
                                         float(initial[i]),physicsClientId=client) for i in slider_indices]
        ip_slider = None
        if ip_preview is not None:
            ip_slider = p.addUserDebugParameter('thumb_ip_match', *ip_preview.limits,
                float(geometry.ip_row @ initial + geometry.ip_offset), physicsClientId=client)
        last_read=0.; snapshot=None; counts={}; notice='T: train sample | V: new validation pose | Q: exit'
        if seed_info:
            notice='TABLE SEED ONLY: match real pose first | T: train | V: validation | Q: exit'
        if ip_match_mode:
            notice='Match MCP, then IP | T: save pair | V: validation | Q: exit'
        fingerprint=sha256(ROOT/'left/linkerhand_l20_left.urdf')
        print(f'Calibration guide ready: {ROOT / "left/linkerhand_l20_left.urdf"}; READ ONLY; T=train, V=validation, Q=exit.',flush=True)
        def read_fresh():
            nonlocal bus
            try:
                require_can_up(args.can)
                if bus is None:
                    bus=can.Bus(channel=args.can,interface='socketcan')
                return read_snapshot(bus)
            except (OSError, RuntimeError, can.CanError):
                if bus is not None:
                    bus.shutdown()
                    bus=None
                raise

        feedback_error=None
        # Keep the display usable if CAN disconnects. A failed query clears
        # feedback and blocks T/V; cached positions never become new samples.
        while scene.connected() and (not args.max_seconds or time.monotonic()-started<args.max_seconds):
            if time.monotonic()-last_read>=.5:
                try:
                    snapshot=read_fresh()
                    feedback_error=None
                except (OSError, RuntimeError, can.CanError) as exc:
                    if str(exc)!=feedback_error:
                        print(f'Feedback unavailable; window stays open, capture disabled: {exc}',flush=True)
                    feedback_error=str(exc)
                    snapshot=None
                last_read=time.monotonic()
            u=initial.copy()
            u[slider_indices]=[p.readUserDebugParameter(item,physicsClientId=client) for item in sliders]
            if (not np.isfinite(u).all() or np.any(u<robot.lo-1e-6) or np.any(u>robot.hi+1e-6)):
                scene.update(None,None,'Invalid joint slider: enter finite values within L20 bounds',
                             'CALIBRATION / READ ONLY',0,
                             title='L20 THUMB MATCH - invalid input; capture disabled',
                             controls='Correct slider to continue | Q: exit')
                keys=scene.handle_keys()
                if keys.get(ord('q'),0)&p.KEY_WAS_TRIGGERED:
                    break
                time.sleep(.02)
                continue
            # Keep GUI endpoint rounding within the existing display limits.
            u=np.clip(u,robot.lo,robot.hi)
            name='thumb_mcp' if ip_match_mode else names[int(np.clip(
                round(p.readUserDebugParameter(selected,physicsClientId=client)),0,len(names)-1))]
            index=G20_JOINTS.index(name)
            points,q=geometry.forward(u)
            pair = None
            if ip_preview is not None:
                try:
                    points,q,pair=ip_preview.pose(u,p.readUserDebugParameter(ip_slider,physicsClientId=client))
                except ValueError as exc:
                    scene.update(None,None,f'Invalid IP slider: {exc}',
                                 'CALIBRATION / READ ONLY',0,
                                 title='L20 THUMB MATCH - invalid input; capture disabled',
                                 controls='Correct thumb_ip_match to continue | Q: exit')
                    keys=scene.handle_keys()
                    if keys.get(ord('q'),0)&p.KEY_WAS_TRIGGERED:
                        break
                    time.sleep(.02)
                    continue
            raw='--' if snapshot is None else str(snapshot['position'][index])
            status=f"CH {index:02d} {name} | raw feedback {raw}"
            thumb_angles=geometry.thumb_angles(u,points) if pair is None else pair['thumb_marker_angle_diagnostics']
            if name.startswith('thumb_'):
                status += (f" | joint {np.degrees(u[robot.active.index(name)]):.1f} deg"
                           f" | IP q {np.degrees(thumb_angles['joint_rad']):.1f} deg"
                           f" | tip segment {np.degrees(thumb_angles['segment_signed_rad']):.1f} deg")
            if pair is not None:
                status = (f"raw15 {raw} | MCP {np.degrees(pair['thumb_mcp_rad']):.1f}"
                          f" | IP {np.degrees(pair['thumb_ip_rad']):.1f}"
                          f" | IP minus L20 {np.degrees(pair['thumb_ip_difference_rad']):+.1f} deg")
                if pair['ip_at_display_limit']:
                    status += ' | LIMIT'
            if snapshot is None:
                status+=' | NO FEEDBACK: CAPTURE DISABLED'
            scene.update(q,points,status,'CALIBRATION / READ ONLY',0,
                         title=('L20 THUMB MATCH - independent IP DISPLAY ONLY' if ip_match_mode else
                                'PROJECT L20 LEFT URDF - match real pose with sliders'),controls=notice)
            keys=scene.handle_keys()
            if keys.get(ord('q'),0)&p.KEY_WAS_TRIGGERED:
                break
            split=next((split for key,split in [('t','train'),('v','validation')]
                        if keys.get(ord(key),0)&p.KEY_WAS_TRIGGERED),None)
            if split:
                try:
                    fresh=None if snapshot is None else read_fresh()
                except (OSError, RuntimeError, can.CanError):
                    fresh=None
                    snapshot=None
                if fresh is None:
                    notice='No fresh feedback: sample rejected; reconnect CAN'
                    continue
                if fresh['nonzero_faults']:
                    notice='Nonzero faults: sample rejected'
                elif max(abs(a-b) for a,b in zip(fresh['position'],snapshot['position']))>2:
                    notice='Hand moved during capture: hold pose and retry'
                else:
                    sample=dict(method='urdf_visual_match',split=split,pose_id=f"visual_{time.time_ns()}",
                        feedback=fresh,urdf_sha256=fingerprint,mapping_sha256=sha256(args.mapping))
                    if pair is None:
                        sample.update(joint=name,urdf_rad=float(u[robot.active.index(name)]),
                            command=fresh['position'][index],
                            full_matched_urdf_angles=dict(zip(robot.active,u.tolist())))
                    else:
                        sample.update(record_type='thumb_coupling_visual_match',sdk_channel=index,
                            raw_position=fresh['position'][index],
                            full_matched_joint_angles_rad=dict(zip(ip_preview.names,q.tolist())),
                            automatically_applied_to_control=False,**pair)
                    sample['thumb_marker_angle_diagnostics'] = thumb_angles
                    if seed_info:
                        sample['display_seed'] = seed_info
                    with args.output.open('a') as stream:
                        stream.write(json.dumps(sample,allow_nan=False)+'\n')
                    counts[name,split]=counts.get((name,split),0)+1
                    notice=f"Saved CH {index} {split}: {counts[name,split]} | T / V / Q"
                    print(json.dumps(sample,allow_nan=False),flush=True)
            time.sleep(.02)
    finally:
        if bus is not None:
            bus.shutdown()
        if scene:
            scene.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mapping',type=Path,default=ROOT/'configs/g20_left_live.yaml')
    sub=p.add_subparsers(dest='action',required=True)
    capture=sub.add_parser('capture',help='Record one independently measured angle with fresh feedback; read-only')
    capture.add_argument('--joint',required=True,choices=[j for j in G20_JOINTS if j])
    capture.add_argument('--urdf-rad',type=float,required=True,help='Independent angle in the audited URDF convention, never table-derived')
    capture.add_argument('--method',choices=METHODS,required=True)
    capture.add_argument('--split',choices=['train','validation'],required=True)
    capture.add_argument('--pose-id',required=True)
    capture.add_argument('--can',default='can0')
    capture.add_argument('--output',type=Path,required=True)
    fit=sub.add_parser('fit',help='Fit and validate observations, writing a new profile')
    fit.add_argument('--samples',type=Path,required=True)
    fit.add_argument('--output',type=Path,required=True)
    fit.add_argument('--max-error-rad',type=float,default=.035)
    guided=sub.add_parser('guide',help='Project-URDF sliders + fresh read-only feedback, T/V collect visual alignment pairs')
    guided.add_argument('--can',default='can0')
    guided.add_argument('--output',type=Path,default=ROOT/'work/g20_calibration/visual_samples.jsonl')
    guided.add_argument('--max-seconds',type=float,default=0,help='Optional bounded smoke check, 0 stays open')
    guided.add_argument('--initial-snapshot',type=Path,
                        help='Seed sliders from a paused diagnostic snapshot; table-derived seed must be visually corrected')
    guided.add_argument('--joint',choices=[j for j in G20_JOINTS if j],
                        help='Initially select this joint for independent visual matching and T/V capture')
    guided.add_argument('--from-feedback',action='store_true',
                        help='Initialize the display from fresh feedback; initial table angles are not measurements')
    guided.add_argument('--thumb-only',action='store_true',help='Show only the four thumb sliders, holding other display joints fixed')
    guided.add_argument('--thumb-ip-match',action='store_true',
                        help='Read-only independent IP display; T/V save MCP/IP pairs, never motor calibration')
    a=p.parse_args(argv)
    cal=G20Calibration(a.mapping)
    if a.action=='guide':
        if a.thumb_ip_match:
            a.thumb_only=True
            if a.joint not in (None, 'thumb_mcp'):
                p.error('thumb-ip-match records the thumb_mcp driver and matched IP as a pair')
            a.joint='thumb_mcp'
            if a.output == ROOT/'work/g20_calibration/visual_samples.jsonl':
                a.output=ROOT/'work/g20_calibration/thumb_coupling_samples.jsonl'
        if a.initial_snapshot and a.from_feedback:
            p.error('choose initial-snapshot or from-feedback')
        if a.thumb_only and a.joint and not a.joint.startswith('thumb_'):
            p.error('thumb-only requires a thumb capture joint')
        if not np.isfinite(a.max_seconds) or a.max_seconds<0:
            p.error('max-seconds must be finite and nonnegative')
        guide(a)
    elif a.action=='capture':
        if not np.isfinite(a.urdf_rad):
            p.error('angle must be finite')
        require_can_up(a.can)
        import can
        with can.Bus(channel=a.can,interface='socketcan') as bus:
            snap=read_snapshot(bus)
        if snap['nonzero_faults']:
            raise RuntimeError('Nonzero fault values; discard this calibration observation')
        sample=dict(joint=a.joint,urdf_rad=a.urdf_rad,command=snap['position'][G20_JOINTS.index(a.joint)],
                    method=a.method,split=a.split,pose_id=a.pose_id,feedback=snap,
                    urdf_sha256=sha256(ROOT/'left/linkerhand_l20_left.urdf'))
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('a') as stream:
            stream.write(json.dumps(sample,allow_nan=False)+'\n')
        print(json.dumps(sample,allow_nan=False))
    else:
        if not np.isfinite(a.max_error_rad) or a.max_error_rad<=0:
            p.error('max-error-rad must be positive and finite')
        if a.samples.suffix.lower()=='.csv':
            with a.samples.open() as f:
                samples=list(csv.DictReader(f))
        else:
            samples=[json.loads(line) for line in a.samples.read_text().splitlines() if line.strip()]
        expected=sha256(ROOT/'left/linkerhand_l20_left.urdf')
        if any(s.get('urdf_sha256',expected)!=expected for s in samples):
            raise ValueError('observations belong to a different URDF')
        cfg=fit_profile(cal,samples,a.max_error_rad)
        cfg['calibration_sample_sha256']=sha256(a.samples)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x') as stream:
            yaml.safe_dump(cfg,stream,sort_keys=False,allow_unicode=True)
        # Read through the exact runtime loader before recommending this profile.
        fitted=G20Calibration(a.output)
        fitted.constrain(MotionMapper().robot)
        print(json.dumps(cfg['joint_calibration'],ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
