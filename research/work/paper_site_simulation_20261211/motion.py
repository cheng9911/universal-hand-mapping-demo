"""Load two held-out motion excerpts and replay the paper's four archived IK routes."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT.parent / 'universal-hand-mapping' / 'work'
for name in ('unseen_morphology_baselines_20261028', 'shared_motion_expansion'):
    sys.path.insert(0, str(ROOT / 'experiments' / name))
from common import P, frame, pose_from_rot, sha
from human_model import ManoData
from urdf_coupling import parse

HANDS = ('linker', 'inspire', 'ability', 'svh')
CLIPS = (
    (10, 'test/Capture0/ROM03_LT_No_Occlusion', 16334, 'A'),
    (11, 'test/Capture1/ROM09_Interaction_Fingers_Touching', 30567, 'B'),
)
SAMPLES = 48
FPS = 24
STEPS = 4
ARCHIVED_ROUTE = 'length_7'

def vector(node, field, default):
    return np.asarray([float(v) for v in (node.get(field, default) if node is not None else default).split()])

def origin(node):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler('xyz', vector(node, 'rpy', '0 0 0')).as_matrix()
    t[:3, 3] = vector(node, 'xyz', '0 0 0')
    return t

class RobotMotion:
    def __init__(self, hand, protocol):
        folder = ARCHIVE / 'multi_robot_ik_revalidation_matched_20261030' / hand
        audit = json.loads((folder / 'model_audit.json').read_text())
        self.path = Path(audit['urdf'])
        self.urdf_hash = sha(self.path)
        self.archived_urdf_hash = protocol['hands_config'][hand]['urdf_sha256']
        if self.urdf_hash != self.archived_urdf_hash:
            # A later visual/inertial URDF revision is acceptable only if every
            # link, joint, transform, axis, limit and mimic matches the audit.
            _, joints, _, root = parse(self.path)
            assert joints == audit.get('joints') and root == audit.get('root')
        archive_path = folder / f'{ARCHIVED_ROUTE}.npz'
        self.archive_hash = sha(archive_path)
        archive_manifest = json.loads((folder / 'complete.json').read_text())
        assert self.archive_hash == archive_manifest['hashes'][archive_path.name]
        self.archive = dict(np.load(archive_path))
        geo = np.load(folder / 'geometry.npz')
        self.c = geo['human_to_robot']
        self.tree = ET.parse(self.path).getroot()
        self.joints = self.tree.findall('joint')
        self.parents = [j.find('parent').get('link') for j in self.joints]
        self.children = [j.find('child').get('link') for j in self.joints]
        self.origins = np.asarray([origin(j.find('origin')) for j in self.joints])
        self.axes = np.asarray([vector(j.find('axis'), 'xyz', '1 0 0') for j in self.joints])
        norm = np.linalg.norm(self.axes, axis=1, keepdims=True)
        self.axes /= np.where(norm > 0, norm, 1)
        self.axes[np.array([j.get('type') == 'fixed' for j in self.joints])] = 0
        self.root = next(iter(set(self.parents) - set(self.children)))
        self.J = {j.get('name'): i for i,j in enumerate(self.joints)}
        assert np.allclose(self.archive['u'] @ np.array(audit['A']).T + np.array(audit['b']), self.archive['q_full'], atol=1e-12)
        self.order = []
        known = {self.root}
        pending = list(range(len(self.joints)))
        while pending:
            ready = [i for i in pending if self.parents[i] in known]
            assert ready
            for i in ready:
                self.order.append(i)
                known.add(self.children[i])
                pending.remove(i)
        if hand == 'linker':
            indices = np.load(ROOT / 'artifacts/custom_mano_left_skeleton.npz')['source_joint_names'][1:]
            self.sites = [(self.root, np.zeros(3))] + [(self.children[self.J[j]], np.zeros(3)) for j in indices]
        else:
            self.sites = [(s['link'], np.asarray(s.get('offset', [0, 0, 0]))) for s in audit['sites']]
        self.to_human = np.eye(4)
        self.to_human[:3, :3] = self.c.T

    def poses(self, q):
        result = {self.root: np.repeat(np.eye(4)[None], len(q), axis=0)}
        r = Rotation.from_rotvec((q[...,None] * self.axes[None]).reshape(-1,3)).as_matrix().reshape(len(q), len(self.joints), 3, 3)
        local = np.broadcast_to(self.origins, (len(q), *self.origins.shape)).copy()
        local[..., :3,:3] = self.origins[None,...,:3,:3] @ r
        for i in self.order:
            result[self.children[i]] = result[self.parents[i]] @ local[:,i]
        return result

    def prepare(self, ix, out_range):
        old_idx = np.searchsorted(self.archive['source_indices'], ix)
        np.testing.assert_array_equal(self.archive['source_indices'][old_idx], ix)
        old = self.archive['q_full'][old_idx]
        q = np.stack([np.interp(out_range, np.arange(len(ix)), col) for col in old.T], axis=1)
        transforms = self.poses(q)
        points = np.stack([(transforms[link] @ np.r_[off,1])[:,:3] for link,off in self.sites],axis=1)
        err = float(np.max(np.abs(points[::STEPS] - self.archive['prediction_robot_m'][old_idx])))
        assert err < 1e-9, err
        lower = [float(j.find('limit').get('lower', '-inf')) if j.find('limit') is not None else -np.inf for j in self.joints]
        upper = [float(j.find('limit').get('upper', '+inf')) if j.find('limit') is not None else np.inf for j in self.joints]
        violation = float(max((q-np.array(upper)).max(), (np.array(lower)-q).max(), 0))
        assert violation < 1e-9
        # Affine mimic relations also hold between recorded samples.
        mimic = 0.
        for i,j in enumerate(self.joints):
            node = j.find('mimic')
            if node is not None:
                expected = float(node.get('multiplier', '1'))*q[:,self.J[node.get('joint')]] + float(node.get('offset', '0'))
                mimic = max(mimic,float(np.max(np.abs(expected-q[:,i]))))
        assert mimic < 1e-10
        return transforms, points @ self.c, dict(max_archive_fk_error_m=err, max_joint_limit_violation_rad=violation,
            max_mimic_error_rad=mimic, archived_success_frames=int(self.archive['success'][old_idx].sum()),
            archive_sha256=self.archive_hash, visual_urdf_sha256=self.urdf_hash,
            archived_urdf_sha256=self.archived_urdf_hash)

def human_vertices(md, source, ix, out_range):
    local = Rotation.from_rotvec(source['theta'][ix,1:].reshape(-1,3)).as_matrix().reshape(len(ix),15,3,3)
    times = np.arange(len(ix))
    r = np.stack([Slerp(times,Rotation.from_matrix(local[:,j]))(out_range).as_matrix() for j in range(15)],axis=1)
    world = np.broadcast_to(np.eye(3),(len(out_range),16,3,3)).copy()
    for i in range(1,16):
        world[:,i] = world[:,P[i]] @ r[:,i-1]
    beta = np.stack([np.interp(out_range,times,v) for v in source['beta'][ix].T],axis=1)
    base = md.template + np.einsum('vck,tk->tvc', md.shape_dirs, beta)
    rest = np.einsum('jv,tvc->tjc',md.jreg,base)
    base -= rest[:,:1]
    rest -= rest[:,:1]
    target = pose_from_rot(world,rest)
    np.testing.assert_allclose(target[::STEPS],source['source'][ix],atol=1e-10,rtol=0)
    posed = base + np.einsum('vck,tk->tvc',md.pose_dirs,(r-np.eye(3)).reshape(len(r),135))
    # MANO skinning uses pose-corrected mesh vertices and the archived local rotations.
    transform = np.einsum('vj,tjab->tvab',md.weights,world)
    offset = np.einsum('vj,tja->tva',md.weights,target-np.einsum('tjab,tjb->tja',world,rest))
    mesh = np.einsum('tvab,tvb->tva',transform,posed)+offset
    return mesh, target, float(np.linalg.norm(rest[:,1]-rest[:,7],axis=-1).mean()*1000)

def load_motion():
    directory = ARCHIVE / 'multi_robot_ik_revalidation_matched_20261030'
    protocol = json.loads((directory/'protocol.json').read_text())
    source_path = ARCHIVE/'expansion/data.npz'
    source_hash = sha(source_path)
    assert source_hash == protocol['data_sha256']
    data = dict(np.load(source_path))
    robots = {h:RobotMotion(h, protocol) for h in HANDS}
    md = ManoData()
    chapters = []
    report = []
    times = np.arange((SAMPLES-1)*STEPS+1)/STEPS
    for subject, seq, start, label in CLIPS:
        mask = (data['usage']=='test_unseen') & (data['subject']==subject) & (data['sequence']==seq)
        available = np.flatnonzero(mask)
        ix = available[data['frame'][available]>=start][:SAMPLES]
        assert len(ix)==SAMPLES and np.all(np.diff(data['frame'][ix])==6)
        assert data['frame'][ix[0]] == start
        print(label, 'archived source frames', data['frame'][ix[[0,-1]]], flush=True)
        mesh, points, width = human_vertices(md, data, ix, times)
        transforms = {h:robot.prepare(ix, times) for h,robot in robots.items()}
        chapters.append((label,mesh,points,width,transforms))
        report.append(dict(label=label,source_subject=int(subject),sequence=seq,
                           first_frame=int(data['frame'][ix[0]]),last_frame=int(data['frame'][ix[-1]]),
                           original_samples=SAMPLES,source_palm_width_mm=width,
                           hands={h:transforms[h][2] for h in HANDS}))
    audit = dict(source_sha256=source_hash,route=ARCHIVED_ROUTE,clip_selection='Two continuous held-out excerpts selected for visible motion and reproducible frame continuity.',
                fps=FPS, interpolation='Slerp for human local angles; linear interpolation of the archived robot joint solutions for playback.',
                scope='Offline kinematic replay of the paper pipeline; illustrative excerpts. No contact physics or hardware evaluation.',
                clips=report)
    (HERE/'video_provenance.json').write_text(json.dumps(audit,indent=2)+'\n')
    return robots, md.faces, frame(data['target_rest'][data['target_group']=='train'].mean(0)), chapters
