"""SDK L20 angle-coordinate model, fixed Custom retraining and offline replay.

No camera, SDK driver, CAN connection or hardware command is used. Historical
URDF/configuration/artifacts remain the defaults in the live application.
"""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from live_control.mapping import FixedCustomDecoder, EDGES, Robot, canonicalize
from live_control.hardware import G20Calibration, G20SDK, G20_JOINTS
from live_control.joint_audit import KinematicTree, sdk_constants
from live_control.ik import solve_direct

DEFAULT_OUT = ROOT / 'work/sdk_l20_offline_20261108'
SDK = Path('/home/franka/linker_hand_python_sdk/linkerhand-python-sdk-main/LinkerHand/utils/mapping.py')
MODEL = ROOT / 'left/sdk_l20/left.urdf'
PROFILE = ROOT / 'configs/l20_left_sdk_angles_offline.yaml'
DATA = ROOT / 'artifacts/interhand_unified_human_to_custom_mano.npz'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def run_script(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)


def record_environment(out):
    dump(out/'environment.json',dict(python=sys.version,executable=sys.executable,
         packages={name:importlib.metadata.version(name) for name in ('numpy','scipy','pybullet','Pillow','PyYAML')},
         numerical_threads={name:os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
         source_sha256={str(path.relative_to(ROOT)):sha(path) for path in (
             Path(__file__),ROOT/'scripts/calibrate_and_validate_shared_to_custom.py',
             ROOT/'scripts/build_sdk_l20_custom_skeleton.py',ROOT/'live_control/mapping.py',
             ROOT/'experiments/shared_motion_expansion/robot.py',ROOT/'live_control/hardware.py')}))


@contextmanager
def offline_only():
    original_socket = socket.socket
    def guarded_socket(family=socket.AF_INET, *args, **kwargs):
        if family == getattr(socket, 'AF_CAN', 29):
            raise RuntimeError('CAN sockets are forbidden in this offline experiment')
        return original_socket(family, *args, **kwargs)
    with patch.object(G20SDK, '__init__', side_effect=RuntimeError('Hardware is forbidden in this offline experiment')), \
            patch.object(socket, 'socket', guarded_socket):
        yield


def make_variant(source, sdk_source, model, profile):
    """Adopt scalar SDK angles; geometry/zero assumptions are explicit."""
    import yaml
    table = sdk_constants(sdk_source)
    tree = ET.parse(source)
    root = tree.getroot()
    root.set('name', 'linkerhand_l20_left_sdk_angles_offline')
    root.insert(0, ET.Comment('Offline SDK L20 angle model; scalar table does not measure axes, zero offsets or physical mimic.'))
    by = {node.attrib['name']: node for node in root.findall('joint')}
    channels, changes = [], []
    for index, name in enumerate(G20_JOINTS):
        if name is None:
            channels.append(dict(index=index, joint=None, fixed=255))
            continue
        lower, upper = table['l20_l_min'][index], table['l20_l_max'][index]
        node = by[name]
        lim = node.find('limit')
        old = dict(lim.attrib)
        lim.set('lower', str(lower)); lim.set('upper', str(upper))
        # Preserve the previously user-selected side-angle sign in geometry.
        # All new profile transforms are identity; there is no second flip.
        if 6 <= index <= 9:
            axis = np.fromstring(node.find('axis').attrib['xyz'], sep=' ')
            node.find('axis').set('xyz', ' '.join(format(-x, '.16g') for x in axis))
        commands = [255, 0] if table['l20_l_derict'][index] == -1 else [0, 255]
        channels.append(dict(index=index, joint=name, radians=[lower, upper], commands=commands,
                             urdf_scale=1.0, urdf_offset_rad=0.0))
        changes.append(dict(joint=name, channel=index, old_limit=old,
                            new_limit=dict(lim.attrib), axis=node.find('axis').attrib['xyz']))
    # Preserve original mimic ratios and offsets, derive passive angle envelopes.
    # The SDK has no independent passive-joint measurements. These envelopes
    # are model assumptions, and intentionally do not claim physical feasibility.
    for name, node in by.items():
        mimic = node.find('mimic')
        if mimic is None:
            continue
        driver = by[mimic.attrib['joint']].find('limit')
        multiplier = float(mimic.attrib.get('multiplier', 1))
        offset = float(mimic.attrib.get('offset', 0))
        values = [multiplier * float(driver.attrib[key]) + offset for key in ('lower', 'upper')]
        lim = node.find('limit'); old = dict(lim.attrib)
        lim.set('lower', format(min(values), '.16g')); lim.set('upper', format(max(values), '.16g'))
        changes.append(dict(joint=name, old_limit=old, new_limit=dict(lim.attrib),
                            reason='derived passive envelope; original mimic ratio and offset retained'))
    for mesh in root.findall('.//mesh'):
        asset = (Path(source).parent / mesh.attrib['filename']).resolve()
        if not asset.is_file():
            raise FileNotFoundError(asset)
        mesh.set('filename', os.path.relpath(asset, Path(model).parent))
    Path(model).parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space='  ')
    tree.write(model, encoding='utf-8', xml_declaration=True)
    config = dict(hand_joint='G20', hand_type='left', calibration_status='sdk_angle_model_offline_only',
                  source=str(Path(sdk_source).resolve()), source_constants=list(table),
                  urdf_reference=os.path.relpath(Path(model).resolve(), ROOT), angle_convention='sdk_l20_left_radians',
                  four_finger_abduction='previous_user_sign_baked_into_urdf_axes',
                  note='Offline model only. SDK scalar ranges do not identify physical axes or zero offsets. Original link origins and mimic ratios are hypotheses.',
                  model_bindings=dict(urdf_sha256=sha(model), sdk_table_sha256=sha(sdk_source)),
                  channels=channels)
    Path(profile).parent.mkdir(parents=True, exist_ok=True)
    Path(profile).write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    return changes


def prepare(out, sdk_source, epochs):
    if (out/'protocol.json').exists():
        raise RuntimeError('This run is already frozen; select a new output directory for a new build')
    backup = out / 'backup/manifest.json'
    if not backup.is_file():
        raise RuntimeError('Create a verified pre-change backup in this output directory first')
    manifest = json.loads(backup.read_text())
    archive = ROOT / manifest['archive']
    if sha(archive) != manifest['archive_sha256']:
        raise RuntimeError('Backup archive checksum mismatch')
    changes = make_variant(ROOT / 'left/linkerhand_l20_left.urdf', sdk_source, MODEL, PROFILE)
    run_script('scripts/build_left_urdf_report.py', '--urdf', MODEL, '--out', out)
    report_path = out / 'left_urdf_fk_report.json'
    report = json.loads(report_path.read_text())
    # A feasible reference is essential: SDK thumb yaw excludes zero. Use the
    # closest feasible angle to zero, not an invented physical open-hand pose.
    tree = KinematicTree(MODEL)
    active = {c['joint']: float(np.clip(0, *c['radians'])) for c in G20Calibration(PROFILE).channels if c['joint']}
    full = active.copy()
    for joint in tree.joints:
        mimic = joint['mimic']
        if mimic is not None:
            full[joint['name']] = float(mimic.get('multiplier', 1)) * active[mimic['joint']] + float(mimic.get('offset', 0))
    _, frames = tree.fk(full)
    report['reference_active_angles_rad'] = active
    report['reference_full_angles_rad'] = full
    report['reference_note'] = 'Closest SDK-feasible pose to zero: thumb yaw=0.122 rad; all other active angles=0. Not a measured open pose.'
    for name, frame in frames.items():
        report['joints'][name]['position_world_at_reference'] = frame['position'].tolist()
        report['joints'][name]['axis_world_at_reference'] = frame['axis'].tolist()
    dump(report_path, report)
    run_script('scripts/build_sdk_l20_custom_skeleton.py', '--report', report_path,
               '--out', out / 'custom_skeleton.npz')
    with np.load(DATA, allow_pickle=True) as data:
        subjects = data['subject_id'].astype(str)
        unique = np.array(sorted(np.unique(subjects)))
        heldout = unique[::max(1, len(unique) // 2)][-2:]
        train = np.flatnonzero(~np.isin(subjects, heldout))
        test = np.flatnonzero(np.isin(subjects, heldout))
        np.savez_compressed(out / 'split.npz', train_indices=train, test_indices=test, subject_id=subjects,
                            sequence_id=data['sequence_id'])
    protocol = dict(status='frozen_before_training', data_sha256=sha(DATA), urdf_sha256=sha(MODEL),
                    sdk_sha256=sha(sdk_source), profile_sha256=sha(PROFILE), skeleton_sha256=sha(out/'custom_skeleton.npz'),
                    split_sha256=sha(out/'split.npz'), seed=7, epochs=epochs, hidden=128, batch_size=128,
                    train_subjects=sorted(set(subjects[train])), test_subjects=heldout.tolist(),
                    train_frames=len(train), test_frames=len(test), data_frames=len(subjects),
                    protocol='Historical fixed-Custom raw-skeleton protocol; human topology, geometric direction/length teacher, 60-input tanh MLP. No new raw annotations or expanded protocol.',
                    reference_active_angles_rad=active, changes=changes,
                    assumptions=['Original link origins and non-side axes retained; no physical zero-offset evidence.',
                                 'Four MCP roll signs from prior user preference are in the URDF axes.',
                                 'Original mimic ratios retained; passive limits follow the SDK driver envelope.',
                                 'Custom is a URDF-sized human-topology skeleton, not native MANO or a robot with mimic removed.'],
                    metric='Per-coordinate RMSE in mm; distal points are terminal joint origins, not surface fingertips.',
                    hardware=dict(opened=False, commands_sent=0, physical_validation='not_performed'))
    dump(out / 'protocol.json', protocol)
    record_environment(out)
    print(f'Frozen split: {len(train)} train, {len(test)} unseen-subject frames; subjects {heldout.tolist()}', flush=True)


def verify_frozen(out):
    p = json.loads((out/'protocol.json').read_text())
    paths = dict(data_sha256=DATA, urdf_sha256=MODEL, profile_sha256=PROFILE,
                 skeleton_sha256=out/'custom_skeleton.npz', split_sha256=out/'split.npz')
    for key, path in paths.items():
        if sha(path) != p[key]:
            raise RuntimeError(f'Frozen input changed: {path}')
    return p


def train(out):
    p = verify_frozen(out)
    checkpoint = out/'decoder.npz'
    if checkpoint.exists():
        raise RuntimeError('Checkpoint already exists; use a new run directory rather than overwrite it')
    started = time.perf_counter()
    run_script('scripts/calibrate_and_validate_shared_to_custom.py', '--data', DATA,
               '--target', out/'custom_skeleton.npz', '--epochs', p['epochs'], '--hidden', p['hidden'],
               '--batch-size', p['batch_size'], '--seed', p['seed'], '--out', out/'decoder')
    result = json.loads((out/'decoder.json').read_text())
    assert result['train_subjects'] == p['train_subjects']
    assert result['unseen_subjects'] == p['test_subjects']
    dump(out/'training.json', dict(epochs=p['epochs'], batch_size=p['batch_size'], seed=p['seed'],
                                  parameters=30512, updates=p['epochs'] * int(np.ceil(p['train_frames']/p['batch_size'])),
                                  seconds=time.perf_counter()-started, checkpoint_sha256=sha(checkpoint),
                                  metrics=result['metrics']))


def load_bundle(out):
    verify_frozen(out)
    training=json.loads((out/'training.json').read_text())
    if sha(out/'decoder.npz')!=training['checkpoint_sha256']:
        raise RuntimeError('Trained checkpoint checksum mismatch')
    decoder = FixedCustomDecoder(out/'decoder.npz', out/'custom_skeleton.npz')
    robot = Robot(MODEL, out/'custom_skeleton.npz')
    calibration = G20Calibration(PROFILE)
    calibration.constrain(robot)
    return decoder, robot, calibration


def sdk_functions(source):
    """Load only pure conversion definitions, never execute the SDK package."""
    selected = {'range_to_arc_left_l20', 'arc_to_range_left_l20', 'scale_value', 'is_within_range'}
    parsed = ast.parse(Path(source).read_text())
    body = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in selected]
    namespace = sdk_constants(source)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace


def validate(out):
    decoder, robot, cal = load_bundle(out)
    tree = KinematicTree(MODEL)
    reference = json.loads((out/'left_urdf_fk_report.json').read_text())
    source = json.loads((out/'backup/manifest.json').read_text())
    sdk = sdk_functions(cal.config['source'])
    rng = np.random.default_rng(20261108)
    names = [j['name'] for j in robot.joints]
    fk_error, jac_error, mimic_error, sdk_error, roundtrip = [], [], [], [], []
    for _ in range(40):
        u = rng.uniform(robot.lo, robot.hi)
        points, q, jac = robot.forward(u, True)
        _, frames = tree.fk(dict(zip(names, q)))
        independent = np.array([[0.,0.,0.]]+[frames[n]['position'] for n in robot.mapnames])
        fk_error.append(float(abs(points-independent).max()))
        for k in range(len(u)):
            delta = np.eye(len(u))[k]*1e-6
            finite = (robot.forward(u+delta)[0]-robot.forward(u-delta)[0])/2e-6
            jac_error.append(float(abs(finite-jac[:,:,k]).max()))
        angles = dict(zip(robot.active, u))
        commands = cal.convert(angles)
        values = [angles.get(n, 0) for n in G20_JOINTS]
        sdk_command = sdk['arc_to_range_left_l20'](values)
        sdk_back = sdk['range_to_arc_left_l20'](commands)
        for c in cal.channels:
            if c['joint'] is None:
                assert commands[c['index']] == 255
                continue
            i = c['index']; name = c['joint']; k = robot.active.index(name)
            np.testing.assert_allclose([robot.lo[k],robot.hi[k]], c['radians'], atol=1e-12)
            sdk_error.append(abs(commands[i]-sdk_command[i]))
            error = abs(cal.inverse(commands)[name]-angles[name])
            roundtrip.append(error)
            assert error <= (c['radians'][1]-c['radians'][0])/510+1e-12
            assert abs(cal.inverse(commands)[name]-sdk_back[i]) < 1e-12
        for i, j in enumerate(robot.joints):
            if j['mimic']:
                m = j['mimic']
                mimic_error.append(abs(q[i]-m['multiplier']*q[names.index(m['joint'])]-m['offset']))
    # Check endpoints, direction, and reserved slots for every channel.
    for c in cal.channels:
        if c['joint'] is None:
            continue
        for value, expected in zip(c['radians'], c['commands']):
            angles = dict(zip(robot.active, (robot.lo+robot.hi)/2))
            angles[c['joint']] = value
            assert cal.convert(angles)[c['index']] == expected
    with np.load(out/'custom_skeleton.npz') as z:
        rest = z['joint_positions']
    _, frames = tree.fk(reference['reference_full_angles_rad'])
    expected = np.array([[0.,0.,0.]]+[frames[n]['position'] for n in robot.mapnames])
    np.testing.assert_allclose(rest, expected, atol=1e-12)
    np.testing.assert_allclose(decoder.to_robot(canonicalize(rest)[0]),rest,atol=1e-12)
    with np.load(out/'decoder.npz') as checkpoint:
        replay = np.stack([decoder.decode_canonical(c) for c in checkpoint['canonical_joints'][::97]])*1000
        np.testing.assert_allclose(replay, checkpoint['network_custom'][::97],atol=1e-9)
    # Reachable FK targets exercise IK independently of human/model reachability.
    reachable = []
    for _ in range(24):
        target = robot.forward(rng.uniform(robot.lo,robot.hi))[0]
        _, _, points, status = solve_direct(robot,target,EDGES, max_nfev=160)
        reachable.append(float(np.sqrt(np.mean((points-target)**2))*1000))
        assert not status['fallback'] and status['full_limit_violation_rad'] < 1e-10
    u0=(robot.lo+robot.hi)/2
    u, _, _, st=robot.solve(robot.forward(robot.hi)[0],previous=u0,dt=.02,max_nfev=80)
    velocity_error=float(np.maximum(abs(u-u0)-robot.velocity*.02,0).max())
    # Headless URDF rendering validates mesh resolution and simulator FK.
    from live_control.urdf_view import URDFScene
    scene = URDFScene(MODEL,names,EDGES)
    bullet_error=[]
    try:
        for _ in range(12):
            points,q=robot.forward(rng.uniform(robot.lo,robot.hi))
            scene.set_pose(q)
            actual=np.array([[0.,0.,0.]]+[
                scene.p.getLinkState(scene.body,scene.indices[n],computeForwardKinematics=True,
                                     physicsClientId=scene.client)[4] for n in robot.mapnames])
            bullet_error.append(float(abs(actual-points).max()))
    finally:
        scene.close()
    protected = {rel: sha(ROOT/rel)==expected for rel,expected in source['files'].items()
                 if rel.startswith(('left/', 'artifacts/', 'configs/'))}
    assert all(protected.values()), 'Historical models/configuration/artifacts changed'
    assert max(fk_error)<1e-9 and max(jac_error)<1e-7 and max(mimic_error)<1e-12
    assert max(sdk_error)<=.500001 and max(bullet_error)<1e-7 and velocity_error<1e-10
    assert max(reachable)<.1, reachable
    assert not cal.usable, 'Offline profile must not authorize hardware control'
    result=dict(independent_fk_max_abs_m=max(fk_error),jacobian_max_abs_m_per_rad=max(jac_error),
                mimic_residual_rad=max(mimic_error),sdk_integer_vs_float_max_units=float(max(sdk_error)),
                quantized_roundtrip_max_rad=max(roundtrip),reachable_targets=24,
                reachable_target_max_coordinate_rmse_mm=max(reachable),
                velocity_violation_rad=velocity_error,pybullet_fk_max_abs_m=max(bullet_error),
                checkpoint_replay=True,protected_legacy_files=len(protected),legacy_hashes_unchanged=True,
                hardware_opened=False,hardware_commands_sent=0,passed=True)
    dump(out/'validation.json',result)
    print(json.dumps(result,indent=2),flush=True)


def replay(out):
    decoder,robot,cal=load_bundle(out)
    with np.load(out/'split.npz') as split:
        indices=split['test_indices']
    with np.load(out/'decoder.npz') as z:
        teacher=z['teacher_custom'][indices]/1000
        cached_canonical=z['canonical_joints'][indices]
        cached_prediction=z['network_custom'][indices]/1000
    with np.load(DATA,allow_pickle=True) as data:
        canonical=np.stack([canonicalize(points)[0] for points in data['human_joints'][indices]])
    np.testing.assert_allclose(canonical,cached_canonical,atol=1e-12)
    prediction=np.stack([decoder.decode_canonical(points) for points in canonical])
    np.testing.assert_allclose(prediction,cached_prediction,atol=1e-12)
    arrays={}; metrics={}; statuses={}
    for route, targets in [('teacher',teacher),('mlp',prediction)]:
        full=[]; active=[]; points=[]; commands=[]; rows=[]
        # Independent poses: array order is not a physical sampling clock.
        for i,target in enumerate(targets):
            u,q,p,status=solve_direct(robot,decoder.to_robot(target),EDGES,max_nfev=80)
            command=cal.convert(dict(zip(robot.active,u)))
            assert np.isfinite(q).all() and status['full_limit_violation_rad']<1e-10
            active.append(u);full.append(q);points.append(p);commands.append(command);rows.append(status)
            if (i+1)%250==0:
                print(f'{route}: {i+1}/{len(targets)} offline poses',flush=True)
        points=np.array(points);reference=decoder.to_robot(teacher)
        target_robot=decoder.to_robot(targets)
        arrays.update({f'{route}_u':np.array(active),f'{route}_q':np.array(full),
                       f'{route}_points':points,f'{route}_commands':np.array(commands)})
        err=(points-reference)*1000;tracking=(points-target_robot)*1000
        metrics[route]=dict(frames=len(points),tracking_coordinate_rmse_mm=float(np.sqrt(np.mean(tracking**2))),
                            end_to_end_coordinate_rmse_mm=float(np.sqrt(np.mean(err**2))),
                            end_to_end_mpjpe_mm=float(np.linalg.norm(err,axis=-1).mean()),
                            converged=sum(s['success'] for s in rows),max_nfev=max(s['nfev'] for s in rows),
                            fallback_count=sum(s['fallback'] for s in rows),
                            max_limit_violation_rad=max(s['full_limit_violation_rad'] for s in rows),
                            limit_active_frames=sum(s['limit_active'] for s in rows),
                            solver_median_ms=float(np.median([s['seconds'] for s in rows])*1000))
        statuses[route]=rows
    arrays.update(source_indices=indices,canonical_source=canonical,
                  teacher_robot=decoder.to_robot(teacher),decoded_robot=decoder.to_robot(prediction))
    np.savez_compressed(out/'replay.npz',**arrays)
    metrics['decoder_coordinate_rmse_mm']=float(np.sqrt(np.mean(((prediction-teacher)*1000)**2)))
    metrics['fresh_decode_from_original_skeletons']=True
    metrics['hardware_commands_sent']=0
    dump(out/'replay_metrics.json',metrics);dump(out/'replay_status.json',statuses)
    render(out,robot,arrays)
    record_environment(out)
    write_report(out)
    print(json.dumps(metrics,indent=2),flush=True)


def render(out,robot,arrays):
    from PIL import Image,ImageDraw
    from live_control.urdf_view import URDFScene
    scene=URDFScene(MODEL,[j['name'] for j in robot.joints],EDGES)
    p=scene.p;client=scene.client
    target=[0,0,.13]
    view=p.computeViewMatrixFromYawPitchRoll(target,.38,90,-20,0,2)
    projection=p.computeProjectionMatrixFOV(45,1.0,.01,2)
    error=np.sqrt(np.mean((arrays['mlp_points']-arrays['teacher_robot'])**2,axis=(1,2)))
    selected=[int(np.argmin(error)),int(np.argsort(error)[len(error)//2]),int(np.argmax(error))]
    snapshots=[]
    try:
        for index in selected:
            scene.set_pose(arrays['mlp_q'][index])
            raw=p.getCameraImage(640,640,view,projection,renderer=p.ER_TINY_RENDERER,physicsClientId=client)[2]
            image=Image.fromarray(np.asarray(raw,dtype=np.uint8).reshape(640,640,4)[:,:,:3])
            draw=ImageDraw.Draw(image);draw.rectangle((0,0,640,44),fill='white')
            draw.text((10,8),f'Offline SDK L20 | source frame {int(arrays["source_indices"][index])}',fill='black')
            draw.text((10,24),f'MLP -> IK -> URDF | coordinate RMSE {error[index]*1000:.3f} mm',fill='black')
            snapshots.append(image)
        canvas=Image.new('RGB',(1920,640),'white')
        for i,image in enumerate(snapshots):canvas.paste(image,(640*i,0))
        canvas.save(out/'urdf_examples.png')
        frames=[]
        for index in np.linspace(0,len(error)-1,60).astype(int):
            scene.set_pose(arrays['mlp_q'][index])
            raw=p.getCameraImage(400,400,view,projection,renderer=p.ER_TINY_RENDERER,physicsClientId=client)[2]
            image=Image.fromarray(np.asarray(raw,dtype=np.uint8).reshape(400,400,4)[:,:,:3])
            draw=ImageDraw.Draw(image);draw.rectangle((0,0,400,32),fill='white')
            draw.text((8,8),f'Offline independent pose | frame {int(arrays["source_indices"][index])}',fill='black')
            frames.append(image)
        frames[0].save(out/'urdf_replay.gif',save_all=True,append_images=frames[1:],duration=150,loop=0)
    finally:scene.close()


def write_report(out):
    p=json.loads((out/'protocol.json').read_text())
    v=json.loads((out/'validation.json').read_text())
    train=json.loads((out/'training.json').read_text())
    r=json.loads((out/'replay_metrics.json').read_text())
    lines=['# SDK L20 新版左手：离线重建与验证','',
           '本轮未连接真机、未打开 CAN、未读取摄像头、未发送硬件命令。原在线默认模型和配置保留。','',
           '## 资产与角度约定','',
           '- 备份：`backup/project_before_sdk_l20.tar.gz`；逐文件及归档哈希：`backup/manifest.json`。',
           '- 新 URDF：`left/sdk_l20/left.urdf`；新配置：`configs/l20_left_sdk_angles_offline.yaml`。',
           '- 16 个主动关节直接采用本机 SDK 的 L20 左手表弧度范围。配置为恒等角度转换。',
           '- 四指侧摆按此前用户指定方向取反，写入 URDF 轴；配置中不再二次取反。',
           '- 保留原始 link、网格、关节原点及 mimic 比例。被动限位按 SDK 驱动范围推导，拇指 IP 上限为 1.498851 rad；这属于模型假设。',
           '- SDK 表不含空间轴、机械零位或实物联动测量；本版本不能据此声称物理角度精度或机械可达性。',
           '- Custom 参考姿态取最近的 SDK 可行零姿态：拇指 yaw=0.122 rad，其余主动关节=0。Custom 是人体拓扑的尺寸代理，不是原生 MANO 网格。','',
           '## 数据与训练','',
           f'使用已有 {p["data_frames"]} 帧历史骨架；训练 {p["train_frames"]} 帧，留出主体 {p["test_subjects"]} 共 {p["test_frames"]} 帧。拆分与输入哈希在训练前冻结。',
           f'沿用固定 Custom 的 60→128→128→48 tanh MLP，seed=7，batch=128，{p["epochs"]} epochs，{train["updates"]} 次 Adam 更新，{train["parameters"]} 参数。',
           '教师为相同单位骨方向与新版 Custom 骨长的几何重建；评价是教师逼近误差。未恢复 18,362 帧扩充协议，也没有未见机器人泛化结论。','',
           '沿用旧流程的教师只消费 Custom 骨长，因此更改机器人关节范围不会让 MLP 学会这些限位；约束仍由后端 IK 处理。训练、解码和渲染均使用本机 `uhm-live` 环境，实际版本见 `environment.json`。','',
           f'人体解码逐坐标 RMSE：训练主体 {train["metrics"]["seen_subject"]["network_joint_rmse_mm"]:.6f} mm；留出主体 {r["decoder_coordinate_rmse_mm"]:.6f} mm。','',
           '## 完整链路回放','',
           '| 路线 | 留出帧数 | 跟踪自身输入 RMSE (mm) | 相对 Custom 教师的端到端 RMSE (mm) | 求解收敛 | 回退 |',
           '|---|---:|---:|---:|---:|---:|']
    for route,label in [('teacher','几何教师 → IK'),('mlp','新 MLP → IK')]:
        m=r[route]
        lines.append(f'| {label} | {m["frames"]} | {m["tracking_coordinate_rmse_mm"]:.6f} | {m["end_to_end_coordinate_rmse_mm"]:.6f} | {m["converged"]}/{m["frames"]} | {m["fallback_count"]} |')
    lines+=['','全部输出有限，关节限位与 mimic 在每帧检查。优化器收敛不代表目标可达；剩余误差及活跃限位记录在 `replay_metrics.json`。',
            '样本按独立姿态求解，不将数组顺序当作物理时间。另以显式合成 dt=0.02 s 验证速度限位。',
            'RMSE 为逐坐标误差；16 点中的末端是末节关节原点，不是表面指尖。人体解码误差和机器人误差分别统计，不相加。','',
            '## 软件与渲染校验','',
            f'- 独立 XML/SE(3) FK 最大差：{v["independent_fk_max_abs_m"]:.3e} m。',
            f'- 解析 Jacobian 与有限差分最大差：{v["jacobian_max_abs_m_per_rad"]:.3e} m/rad。',
            f'- mimic 最大残差：{v["mimic_residual_rad"]:.3e} rad；速度超限：{v["velocity_violation_rad"]:.3e} rad。',
            f'- 24 个合成可达目标的最大逐坐标 RMSE：{v["reachable_target_max_coordinate_rmse_mm"]:.6f} mm。',
            f'- PyBullet 网格关节坐标对 FK 最大差：{v["pybullet_fk_max_abs_m"]:.3e} m。',
            '- 逐通道 SDK 纯函数对照、端点与整数反算量化界限通过；预留槽固定 255；权重重载回放通过。',
            '- 完整回放从原始已存骨架重新规范化、实际加载新权重解码，不以训练缓存代替推理；与缓存输出逐值对照通过。',
            f'- 原 URDF、配置和历史 artifacts 共 {v["protected_legacy_files"]} 个文件哈希保持一致。',
            '- 配套全量测试结果见 `tests.log`；原资产/历史权重检查见 `legacy_asset_verification.json`，备份逐文件验证见 `backup/verification.json`。',
            '- `urdf_examples.png` 为最小/中位/最大误差模型截图，`urdf_replay.gif` 为独立姿态展示，不是物理时间序列。','',
            '## 重跑与查看','',
            '在项目根目录、`uhm-live` 环境运行：','',
            '```bash',
            f'cd "{ROOT}"',
            'conda activate uhm-live',
            'python -m experiments.sdk_l20_offline_20261108.run --stage test',
            'python -m experiments.sdk_l20_offline_20261108.run --stage view',
            '```','',
            '`view` 只读保存的关节角并显示新版 URDF，无硬件选项；Q/Esc 关闭。完整命令和输入哈希保存在 `protocol.json`、`training.json`。',
            '新 profile 标记 `sdk_angle_model_offline_only`，不授予真机发送权限。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def view(out):
    from live_control.urdf_view import URDFScene
    _,robot,_=load_bundle(out)
    with np.load(out/'replay.npz') as z:
        poses=z['mlp_q'];targets=z['decoded_robot']
    scene=URDFScene(MODEL,[j['name'] for j in robot.joints],EDGES,gui=True)
    try:
        for i in range(len(poses)):
            if not scene.p.isConnected(scene.client):break
            keys=scene.handle_keys()
            if any(keys.get(k,0)&scene.p.KEY_WAS_TRIGGERED for k in (ord('q'),27)):break
            scene.update(poses[i],targets[i],f'Independent offline pose {i+1}/{len(poses)}','OFFLINE',0,
                         title='SDK L20 angle URDF | offline replay',controls='Q/Esc: close | no hardware')
            time.sleep(.04)
    finally:scene.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','build','train','test','replay','view'],default='all')
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--sdk-source',type=Path,default=SDK)
    parser.add_argument('--epochs',type=int,default=160)
    args=parser.parse_args()
    if args.epochs<=0:parser.error('--epochs must be positive')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with offline_only():
        if args.stage in ('all','build'):prepare(out,args.sdk_source,args.epochs)
        if args.stage in ('all','train'):train(out)
        if args.stage in ('all','test'):validate(out)
        if args.stage in ('all','replay'):replay(out)
        if args.stage=='view':view(out)


if __name__=='__main__':main()
