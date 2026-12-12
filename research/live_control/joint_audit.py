"""Reproducible per-joint URDF/SDK audit. Offline; never opens CAN."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .hardware import G20Calibration, G20_JOINTS, sdk_root
from .mapping import ROOT, MotionMapper
from .diagnose_g20 import ACTIVE_SLOTS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class KinematicTree:
    """Independent XML + SE(3) implementation; axes follow URDF's joint frame."""
    def __init__(self, path):
        self.path = Path(path)
        root = ET.parse(path).getroot()
        self.joints = []
        for node in root.findall('joint'):
            def vector(tag, key, default):
                entry = node.find(tag)
                return np.fromstring(default if entry is None else entry.attrib.get(key, default), sep=' ')
            origin = np.eye(4)
            origin[:3, :3] = Rotation.from_euler('xyz', vector('origin', 'rpy', '0 0 0')).as_matrix()
            origin[:3, 3] = vector('origin', 'xyz', '0 0 0')
            axis = vector('axis', 'xyz', '1 0 0')
            axis /= np.linalg.norm(axis)
            lim, mimic = node.find('limit'), node.find('mimic')
            self.joints.append(dict(name=node.attrib['name'], type=node.attrib['type'],
                                    parent=node.find('parent').attrib['link'], child=node.find('child').attrib['link'],
                                    origin=origin, axis=axis,
                                    limits={} if lim is None else {k: float(v) for k, v in lim.attrib.items()},
                                    mimic=None if mimic is None else dict(mimic.attrib)))
        self.by_name = {j['name']: j for j in self.joints}
        child = {j['child'] for j in self.joints}
        self.root = next(n.attrib['name'] for n in root.findall('link') if n.attrib['name'] not in child)

    def fk(self, angles=None):
        angles = angles or {}
        links, frames = {self.root: np.eye(4)}, {}
        remaining = list(self.joints)
        while remaining:
            progress = False
            for j in remaining[:]:
                if j['parent'] not in links:
                    continue
                frame = links[j['parent']] @ j['origin']
                axis = frame[:3, :3] @ j['axis']
                frames[j['name']] = dict(position=frame[:3, 3].copy(), axis=axis)
                motion = np.eye(4)
                if j['type'] in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(j['axis'] * angles.get(j['name'], 0)).as_matrix()
                elif j['type'] == 'prismatic':
                    motion[:3, 3] = j['axis'] * angles.get(j['name'], 0)
                links[j['child']] = frame @ motion
                remaining.remove(j)
                progress = True
            if not progress:
                raise ValueError('URDF has a disconnected or cyclic joint graph')
        return links, frames


def sdk_constants(path):
    names = {'l20_l_min', 'l20_l_max', 'l20_l_derict'}
    result = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    result[target.id] = ast.literal_eval(node.value)
    if set(result) != names:
        raise ValueError('Incomplete L20 left table in SDK source')
    return result


def sdk_groups(path):
    tree = ast.parse(Path(path).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'cmd_range_to_joint_range':
            for child in ast.walk(node):
                if isinstance(child, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'finger_mapping' for t in child.targets):
                    return list(ast.literal_eval(child.value).values())
    raise ValueError('Cannot find G20 finger packing map')


def audit(urdf_path, mapping_path, sdk_path):
    tree = KinematicTree(urdf_path)
    robot = MotionMapper().robot
    cal = G20Calibration(mapping_path)
    root = sdk_root(sdk_path)
    table_path, driver_path = root / 'LinkerHand/utils/mapping.py', root / 'LinkerHand/core/can/linker_hand_g20_can.py'
    table, groups = sdk_constants(table_path), sdk_groups(driver_path)
    _, zero_frames = tree.fk()
    baseline = (robot.lo + robot.hi) / 2
    full_names = [j['name'] for j in robot.joints]
    q = robot.A @ baseline + robot.b
    links, frames = tree.fk(dict(zip(full_names, q)))
    points = np.array([[0., 0., 0.]] + [frames[n]['position'] for n in robot.mapnames])
    model_points, _ = robot.forward(baseline)
    bounded=copy_calibration_robot(cal)
    rows = []
    for c in cal.channels:
        index, name = c['index'], c['joint']
        if name is None:
            rows.append(dict(channel=index, joint=None, status='reserved', fixed=255))
            continue
        j = tree.by_name[name]
        k = robot.active.index(name)
        delta = np.eye(len(baseline))[k] * 1e-6
        def independent(u):
            _, f = tree.fk(dict(zip(full_names, robot.A @ u + robot.b)))
            return np.array([[0., 0., 0.]] + [f[n]['position'] for n in robot.mapnames])
        finite = (independent(baseline + delta) - independent(baseline - delta)) / 2e-6
        _, _, jac = robot.forward(baseline, True)
        slot = ACTIVE_SLOTS[index]
        aliases = [(finger, col) for finger, group in enumerate(groups) for col, source in enumerate(group) if source == index]
        zero = {n: 0.0 for n in G20_JOINTS if n}
        record = dict(channel=index, joint=name, parent=j['parent'], child=j['child'],
                      local_axis=j['axis'].tolist(), world_axis_at_zero=zero_frames[name]['axis'].tolist(),
                      origin_xyz=j['origin'][:3, 3].tolist(), origin_rpy=Rotation.from_matrix(j['origin'][:3,:3]).as_euler('xyz').tolist(),
                      urdf_limits=[j['limits']['lower'], j['limits']['upper']],
                      coupled_urdf_limits=[float(robot.lo[k]), float(robot.hi[k])],
                      sdk_angle_range=[table['l20_l_min'][index], table['l20_l_max'][index]],
                      sdk_direction=table['l20_l_derict'][index],
                      active_protocol_slot=list(slot), protocol_slot_matches=groups[slot[0]][slot[1]] == index,
                      protocol_aliases=[list(x) for x in aliases if x != slot],
                      candidate_transform={'scale': c.get('urdf_scale', c.get('urdf_sign', 1)), 'offset_rad': c.get('urdf_offset_rad', 0)},
                      candidate_command_at_urdf_zero=cal.convert(zero)[index],
                      limits_equal=np.allclose([robot.lo[k],robot.hi[k]], [table['l20_l_min'][index], table['l20_l_max'][index]]),
                      finite_difference_vs_analytic_max_error=float(np.max(np.abs(finite - jac[:,:,k]))),
                      motion_derivative_m_per_rad=finite.tolist(),
                      mimic_followers=[{'joint': full_names[i], 'multiplier': float(robot.A[i,k]), 'offset': float(robot.b[i])}
                                       for i in range(len(full_names)) if full_names[i] != name and robot.A[i,k] != 0],
                      physical_status='unmeasured', sdk_axis_status='not_defined_by_scalar_table')
        a=bounded.active.index(name)
        samples=[]
        for angle in np.linspace(bounded.lo[a],bounded.hi[a],9):
            values={n:float((bounded.lo[t]+bounded.hi[t])/2) for t,n in enumerate(bounded.active)}
            values[name]=float(angle)
            command=cal.convert(values)
            back=cal.inverse(command)[name]
            samples.append(dict(urdf_rad=float(angle),command=command[index],inverse_urdf_rad=back,
                                roundtrip_error_rad=abs(back-angle),
                                actual_protocol_byte=command[groups[slot[0]][slot[1]]]))
        record['software_sweep']=samples
        record['roundtrip_max_error_rad']=max(s['roundtrip_error_rad'] for s in samples)
        rows.append(record)
    passive = [dict(name=j['name'], mimic=j['mimic'], limits=j['limits']) for j in tree.joints if j['mimic']]
    return dict(sources={str(p): sha256(p) for p in (Path(urdf_path),Path(mapping_path),table_path,driver_path)},
                angle_convention=cal.config.get('angle_convention', 'unspecified'),
                independent_fk_max_error_m=float(np.max(np.abs(points-model_points))),
                active_joint_count=len(robot.active), passive_joint_count=len(passive),
                channels=rows, passive=passive,
                conclusions=['The scalar SDK table defines neither joint axes nor a rigid zero-pose transform.',
                             'Range endpoints alone cannot identify sign, gain, offset, or physical zero.',
                             'A round-trip test validates software consistency, not physical calibration.'])


def copy_calibration_robot(cal):
    robot=MotionMapper().robot
    cal.constrain(robot)
    return robot


def compare_reference(source, path):
    """No name-based inference of units/sign: compare zero frames and axes."""
    reference=KinematicTree(path)
    source_links, a=source.fk()
    reference_links, b=reference.fk()
    rows=[]
    for j in source.joints:
        name=j['name']
        match=name
        if match not in reference.by_name:
            rows.append(dict(joint=name,status='no_matching_semantic_name'))
            continue
        other=reference.by_name[match]
        dot=float(np.clip(np.dot(a[name]['axis'],b[match]['axis']),-1,1))
        zero_delta=Rotation.from_matrix(source_links[j['child']][:3,:3].T @ reference_links[other['child']][:3,:3]).magnitude()
        parallel=abs(abs(dot)-1)<1e-5
        rows.append(dict(joint=name,reference_joint=match,axis_dot=dot,
                         axis_separation_degrees=float(np.degrees(np.arccos(dot))),
                         zero_frame_difference_degrees=float(np.degrees(zero_delta)),
                         origin_displacement_m=(b[match]['position']-a[name]['position']).tolist(),
                         reference_axis=b[match]['axis'].tolist(),reference_limits=other['limits'],
                         source_mimic=j['mimic'],reference_mimic=other['mimic'],
                         relative_rotation_direction_scale=(1 if dot>0 else -1) if parallel else None,
                         status='parallel_axis_only_zero_and_gain_unmeasured' if parallel else 'nonparallel_axes_no_exact_scalar_transform'))
    return dict(path=str(path),sha256=sha256(path),base_alignment='identity manufacturer CAD convention; not a measured mounting transform',
                rows=rows)


def write_report(report, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    lines=['# 项目 L20 左手 URDF → SDK L20 左手表逐关节审计', '',
           f"角度约定：`{report['angle_convention']}`。SDK方向标记描述数值映射；各关节附加角度变换见JSON的candidate_transform。", '',
           '这是文件级运动学和协议验证；实物标定状态逐项保留为未测量。SDK标量表未提供关节轴或零位坐标系，无法仅由min/max推导空间轴向转换。', '',
           '|通道|关节|零位世界轴|URDF有效范围 rad|SDK表范围 rad|候选零位命令|协议槽|实物状态|',
           '|---|---|---|---|---|---:|---|---|']
    for row in report['channels']:
        if not row['joint']:
            lines.append(f"|{row['channel']}|预留||||255||固定值|")
            continue
        fmt=lambda x: ', '.join(f'{v:.4f}' for v in x)
        lines.append(f"|{row['channel']}|{row['joint']}|{fmt(row['world_axis_at_zero'])}|{fmt(row['coupled_urdf_limits'])}|{fmt(row['sdk_angle_range'])}|{row['candidate_command_at_urdf_zero']}|{row['active_protocol_slot']}|未测量|")
    lines += ['', '## 验证与范围', '',
              f"独立XML/FK与原IK位置最大差异：{report['independent_fk_max_error_m']:.3e} m。",
              f"逐驱动轴有限差分与解析Jacobian最大差异：{max(r.get('finite_difference_vs_analytic_max_error',0) for r in report['channels']):.3e} m/rad。",
              f"{report['active_joint_count']}个独立量、{report['passive_joint_count']}个mimic量；16个有效协议槽逐项核对。", '',
              'SDK内部还把通道15/16复制到其他手指的预留列；不能把“只有一个SDK数组元素改变”当作“只有一个CAN载荷字节改变”。具体列见JSON的protocol_aliases。', '',
              '## mimic约束', '']
    for row in report['passive']:
        lines.append(f"- {row['name']}: {row['mimic']}；限位 {row['limits']}")
    for reference in report.get('reference_comparisons',[]):
        lines+=['',f"## 版本对照：{Path(reference['path']).name}",'',
                '比较按厂商CAD基坐标作单位变换；这不是实物安装坐标标定。轴平行只确定相对转角的方向，不能确定电机角度表零点。', '',
                '|项目关节|对照关节|轴夹角 °|零位子坐标系差 °|相对运动方向|',
                '|---|---|---:|---:|---|']
        for row in reference['rows']:
            if 'axis_dot' in row:
                lines.append(f"|{row['joint']}|{row['reference_joint']}|{row['axis_separation_degrees']:.3f}|{row['zero_frame_difference_degrees']:.3f}|{row['relative_rotation_direction_scale']}|")
    lines += ['', '## 输入指纹', ''] + [f'- `{p}`: `{h}`' for p,h in report['sources'].items()]
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sdk-root',default='/home/franka/linker_hand_python_sdk')
    p.add_argument('--mapping',type=Path,default=ROOT/'configs/g20_left_live.yaml')
    p.add_argument('--output',type=Path,default=ROOT/'work/live_control_validation/l20_joint_audit')
    a=p.parse_args()
    report=audit(ROOT/'left/linkerhand_l20_left.urdf',a.mapping,a.sdk_root)
    source=KinematicTree(ROOT/'left/linkerhand_l20_left.urdf')
    # Only the current L20 reference is relevant to the selected convention.
    # Read the previously downloaded file without loading any archived model.
    reference=ROOT/'work/live_control_validation/joint_calibration_audit/official_urdf/L20__left__linkerhand_l20_left.urdf'
    report['reference_comparisons']=[compare_reference(source,reference)] if reference.is_file() else []
    write_report(report,a.output)
    print(json.dumps({'report':str(a.output/'REPORT.md'),'active':report['active_joint_count'],
                      'physical_calibrated':0,'mismatched_ranges':sum(not r.get('limits_equal',True) for r in report['channels'])}))


if __name__=='__main__':
    main()
