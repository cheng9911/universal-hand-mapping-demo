"""Prepare local licensed MANO assets and headless official TBS annotations.

Only the official automatic candidate is used for static mesh annotation. No
test motion or reference error chooses the axes. Interactive corrections are
not performed; this calibration choice is explicitly saved.
"""
import runtime
from human_model import *
from common import load_mano, dump, sha
import ast, pickle
import torch
import trimesh
from trimesh.geometry import weighted_vertex_normals
from trimesh.ray.ray_pyembree import RayMeshIntersector
from trimesh.triangles import points_to_barycentric
from utils.mesh import axis_to_bary
from utils.armatures import MANOArmature


def prepare_assets():
    root=runtime.WORK/'assets/models/mano';root.mkdir(parents=True,exist_ok=True)
    provenance={}
    for hand in ['LEFT','RIGHT']:
        source=ROOT/f'mano_v1_2/models/MANO_{hand}.pkl'
        with source.open('rb') as f:raw=ManoUnpickler(f,encoding='latin1').load()
        raw['shapedirs']=load_mano(source)['shapedirs']
        target=root/source.name
        if not target.exists():
            with target.open('xb') as f:pickle.dump(raw,f,protocol=4)
        provenance[hand]=dict(source=str(source),source_sha256=sha(source),local_asset_sha256=sha(target),change='Chumpy shapedirs evaluated to ndarray; original licensed asset untouched; native S2H applies left correction')
    dump(runtime.WORK/'assets/asset_provenance.json',provenance)
    return root.parent


def make_axes(path):
    source=runtime.WORK/'upstream/Semantics2Hands/run/calculate_mano_axis.py'
    # Execute the two unmodified pure numerical functions without importing the
    # interactive Open3D/Pyglet viewer. Bodies remain in the pinned upstream file.
    tree=ast.parse(source.read_text())
    names={'bary_point_normals','estimate_axis_from_mesh'}
    module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    namespace=dict(np=np,trimesh=trimesh,Trimesh=trimesh.Trimesh,weighted_vertex_normals=weighted_vertex_normals,RayMeshIntersector=RayMeshIntersector,points_to_barycentric=points_to_barycentric)
    exec(compile(module,str(source),'exec'),namespace)
    result={}
    for right,key in [(False,'lhand'),(True,'rhand')]:
        arm=MANOArmature(right,str(path),shape=torch.zeros(1,10))
        vertices=arm.verts.detach().numpy().squeeze()
        mesh=trimesh.Trimesh(vertices=vertices,faces=arm.mano_model.faces,process=False)
        joints=arm.joints.detach().numpy().squeeze()
        axes=[];barys=[];triangles=[]
        for indices in arm.finger_indices_in_hand:
            origin=joints[indices[2]];twist=joints[indices[3]]-origin;twist/=np.linalg.norm(twist)
            directions,index=namespace['estimate_axis_from_mesh'](mesh,origin,twist)
            splay=directions[index]
            if splay[1]<0:splay=-splay
            bend=np.cross(splay,twist)
            bary,tri=axis_to_bary(mesh,bend,origin)
            axes.append(np.stack([twist,bend,splay]));barys.append(bary);triangles.append(tri)
        result[key]=np.array(axes);result[f'{key}_bend_bary']=np.array(barys);result[f'{key}_bend_index_tri']=np.array(triangles)
    target=runtime.WORK/'assets/mano_finger_axis.pkl'
    with target.open('xb') as f:pickle.dump(result,f)
    dump(runtime.WORK/'assets/axis_provenance.json',dict(upstream_source_sha256=sha(source),axis_sha256=sha(target),selection='Official estimate_axis_from_mesh candidate; sign convention and barycentric conversion from official annotation script; no manual correction',data='Zero-beta static MANO meshes only, no motion data',skeleton_order='Official S2H middle,ring,pinky,index,thumb',license='Official code MIT; MANO model stays local'))


if __name__=='__main__':
    torch.set_num_threads(1)
    path=prepare_assets()
    if not (runtime.WORK/'assets/mano_finger_axis.pkl').exists():make_axes(path)
    with (runtime.WORK/'assets/mano_finger_axis.pkl').open('rb') as f:axes=pickle.load(f)
    arm=MANOArmature(False,str(path),axes,shape=torch.zeros(1,10))
    print('Prepared axes',arm.m_tbs.shape,'rest finite',torch.isfinite(arm.rest_pose).all().item())
