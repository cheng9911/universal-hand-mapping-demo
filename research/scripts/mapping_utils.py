"""Small, dependency-light geometry utilities shared by dataset adapters."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class ChumpyShim:
    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state


class ManoUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("chumpy.ch", "Ch"), ("chumpy.reordering", "Select")}:
            return ChumpyShim
        return super().find_class(module, name)


def load_mano(path: str | Path):
    with open(path, "rb") as handle:
        data = ManoUnpickler(handle, encoding="latin1").load()
    shapedirs = data["shapedirs"]
    if hasattr(shapedirs, "a") and hasattr(shapedirs.a, "x"):
        shapedirs = shapedirs.a.x
    return {
        "v_template": np.asarray(data["v_template"], dtype=float),
        "shapedirs": np.asarray(shapedirs, dtype=float)[:, :, :10],
        "jreg": data["J_regressor"],
        "parents": np.asarray(data["kintree_table"][0], dtype=np.int64),
        "template_joints": np.asarray(data["J"], dtype=float),
    }


def mano_rest_joints(model, beta):
    vertices = model["v_template"] + np.einsum("vci,i->vc", model["shapedirs"], beta)
    return np.asarray(model["jreg"].dot(vertices), dtype=float)


def fk(rest, theta, parents):
    rest = np.asarray(rest, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(len(rest), 3)
    positions = np.zeros_like(rest)
    world_rot = [np.eye(3) for _ in range(len(rest))]
    positions[0] = rest[0]
    for joint in range(1, len(rest)):
        parent = int(parents[joint])
        local_rot = Rotation.from_rotvec(theta[joint]).as_matrix()
        world_rot[joint] = world_rot[parent] @ local_rot
        positions[joint] = positions[parent] + world_rot[parent] @ (rest[joint] - rest[parent])
    return positions, world_rot


def target_parents(edges):
    edges = np.asarray(edges, dtype=int)
    parents = np.full(int(edges.max()) + 1, -1, dtype=np.int64)
    for parent, child in edges:
        parents[int(child)] = int(parent)
    return parents


def target_positions_from_directions(human_joints, target_rest, parents):
    """Reconstruct target-size joints from human bone directions and target lengths."""
    human_joints = np.asarray(human_joints, dtype=float)
    target_rest = np.asarray(target_rest, dtype=float)
    target = np.zeros_like(target_rest)
    target[0] = target_rest[0]
    for joint in range(1, len(target_rest)):
        parent = int(parents[joint])
        human_bone = human_joints[joint] - human_joints[parent]
        norm = np.linalg.norm(human_bone)
        if norm < 1e-9:
            human_bone = target_rest[joint] - target_rest[parent]
            norm = np.linalg.norm(human_bone)
        target_bone = target_rest[joint] - target_rest[parent]
        target[joint] = target[parent] + np.linalg.norm(target_bone) * human_bone / norm
    return target


def theta_from_target_positions(target_positions, target_rest, parents):
    """Find the minimum-twist local rotations reproducing target bone directions."""
    target_positions = np.asarray(target_positions, dtype=float)
    target_rest = np.asarray(target_rest, dtype=float)
    theta = np.zeros((len(target_rest), 3), dtype=float)
    world_rot = [np.eye(3) for _ in range(len(target_rest))]
    for joint in range(1, len(target_rest)):
        parent = int(parents[joint])
        rest_bone = target_rest[joint] - target_rest[parent]
        desired_world = target_positions[joint] - target_positions[parent]
        rest_bone /= max(np.linalg.norm(rest_bone), 1e-9)
        desired_local = world_rot[parent].T @ (desired_world / max(np.linalg.norm(desired_world), 1e-9))
        # A one-vector alignment has an unconstrained twist and scipy emits a
        # warning.  Use the minimum-angle Rodrigues rotation explicitly.
        cross = np.cross(rest_bone, desired_local)
        dot = float(np.clip(np.dot(rest_bone, desired_local), -1.0, 1.0))
        if dot > 1.0 - 1e-8:
            local = Rotation.identity()
        elif dot < -1.0 + 1e-8:
            axis = np.array([1.0, 0.0, 0.0])
            if abs(np.dot(axis, rest_bone)) > 0.9:
                axis = np.array([0.0, 1.0, 0.0])
            axis -= axis.dot(rest_bone) * rest_bone
            axis /= max(np.linalg.norm(axis), 1e-9)
            local = Rotation.from_rotvec(np.pi * axis)
        else:
            skew = np.array([[0.0, -cross[2], cross[1]], [cross[2], 0.0, -cross[0]], [-cross[1], cross[0], 0.0]])
            matrix = np.eye(3) + skew + (skew @ skew) * ((1.0 - dot) / np.dot(cross, cross))
            local = Rotation.from_matrix(matrix)
        theta[joint] = local.as_rotvec()
        world_rot[joint] = world_rot[parent] @ local.as_matrix()
    return theta


def geometry_teacher(human_joints, target_rest, parents):
    target_positions = target_positions_from_directions(human_joints, target_rest, parents)
    theta = theta_from_target_positions(target_positions, target_rest, parents)
    reconstructed, _ = fk(target_rest, theta, parents)
    return theta, reconstructed, target_positions
