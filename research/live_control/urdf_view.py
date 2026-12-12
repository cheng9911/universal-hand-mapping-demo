"""URDF mesh preview in a separate process; never imports or connects the SDK."""
from contextlib import contextmanager
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

import numpy as np
from .fingertips import TIP_EDGES


@contextmanager
def _bullet_urdf(urdf_path):
    path = Path(urdf_path).resolve()
    document = ET.parse(path)
    meshes = document.findall(".//mesh[@filename]")
    if not any(Path(mesh.get("filename")).suffix.lower() == ".glb" for mesh in meshes):
        yield path
        return

    # Bullet reads STL but cannot load the Inspire visual GLBs. Bake the
    # GLB scene transforms into each mesh, preserving the URDF's link frames.
    import trimesh

    with TemporaryDirectory(prefix="uhm-urdf-") as directory:
        directory = Path(directory)
        converted = {}
        for mesh in meshes:
            source = (path.parent / mesh.get("filename")).resolve()
            if source.suffix.lower() == ".glb":
                if source not in converted:
                    destination = directory / f"{len(converted)}.stl"
                    scene = trimesh.load(source, force="scene", process=False)
                    scene.to_geometry().export(destination)
                    converted[source] = destination
                source = converted[source]
            mesh.set("filename", str(source))
        viewer_path = directory / path.name
        document.write(viewer_path, encoding="utf-8", xml_declaration=True)
        yield viewer_path


class URDFScene:
    """Display full IK joint angles by name, including explicit mimic values."""

    def __init__(self, urdf_path, joint_names, edges, gui=False, window_size=(800,700), shadows=True,
                 *, rest_pose=None):
        import pybullet as p
        self.p = p
        self.client = p.connect(p.GUI if gui else p.DIRECT,
                                options=f"--width={int(window_size[0])} --height={int(window_size[1])}")
        if self.client < 0:
            raise RuntimeError("Cannot open the URDF viewer")
        try:
            with _bullet_urdf(urdf_path) as viewer_path:
                self.body = p.loadURDF(str(viewer_path), useFixedBase=True,
                                       flags=p.URDF_IGNORE_COLLISION_SHAPES,
                                       physicsClientId=self.client)
            self.joint_names = tuple(joint_names)
            self.indices = {p.getJointInfo(self.body, i, physicsClientId=self.client)[1].decode(): i
                            for i in range(p.getNumJoints(self.body, physicsClientId=self.client))}
            if set(self.indices) != set(self.joint_names):
                raise ValueError("Viewer URDF joints differ from the IK model")
            self._joint_indices = [self.indices[name] for name in self.joint_names]
            self._batch_reset = getattr(p, "resetJointStatesMultiDof", None)
            self._last_pose = None
            self.edges = tuple(tuple(edge) for edge in edges)
            self.base_edges = self.edges
            self.lines = [-1] * len(self.edges)
            self.text = [-1] * 3
            self._last_labels = [None] * 3
            self._drawn_target = None
            self.target = None
            self.target_visible = True
            self.has_pose = False
            self._mouse_drag = None
            self.set_pose(np.zeros(len(self.joint_names)) if rest_pose is None else rest_pose)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, int(shadows), physicsClientId=self.client)
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0, physicsClientId=self.client)
            self.reset_camera()
        except Exception:
            self.close()
            raise

    def reset_camera(self):
        self._mouse_drag = None
        self.p.resetDebugVisualizerCamera(0.30, 90, -15, [0, 0, 0.15], physicsClientId=self.client)

    def _handle_mouse(self, keys):
        p = self.p
        events = p.getMouseEvents(physicsClientId=self.client)
        if keys.get(p.B3G_ALT, 0) & p.KEY_IS_DOWN:
            # Leave Bullet's native Alt gestures alone, avoiding double orbit.
            self._mouse_drag = None
            return
        camera = None
        for kind, x, y, button, state in events:
            if kind == 2 and button == 0:
                self._mouse_drag = None if state & p.KEY_WAS_RELEASED else (x, y)
            elif kind == 1 and self._mouse_drag is not None:
                dx, dy = x - self._mouse_drag[0], y - self._mouse_drag[1]
                self._mouse_drag = (x, y)
                if dx or dy:
                    if camera is None:
                        camera = p.getDebugVisualizerCamera(physicsClientId=self.client)
                        yaw, pitch = camera[8:10]
                    yaw -= dx * .35
                    pitch = float(np.clip(pitch - dy * .35, -89, 89))
        if camera is not None:
            # Accumulate all moves in the batch before updating the renderer.
            # Keep the current native wheel/pan distance and target.
            p.resetDebugVisualizerCamera(camera[10], yaw, pitch, camera[11], physicsClientId=self.client)

    def set_pose(self, q_full):
        q = np.asarray(q_full, dtype=float)
        if q.shape != (len(self.joint_names),) or not np.isfinite(q).all():
            raise ValueError("Viewer requires a complete finite IK joint vector")
        if np.array_equal(q, self._last_pose):
            return
        if self._batch_reset is not None:
            self._batch_reset(self.body, self._joint_indices, targetValues=q[:, None].tolist(),
                              physicsClientId=self.client)
        else:
            for index, value in zip(self._joint_indices, q):
                self.p.resetJointState(self.body, index, float(value), physicsClientId=self.client)
        self._last_pose = q.copy()
        # Pure kinematic display: no simulation step, gravity, or motor commands.

    def _draw_target(self):
        p = self.p
        if self.target is None or not self.target_visible:
            if self._drawn_target is None:
                return
            for item in self.lines:
                if item >= 0:
                    p.removeUserDebugItem(item, physicsClientId=self.client)
            self.lines = [-1] * len(self.edges)
            self._drawn_target = None
            return
        if np.array_equal(self.target, self._drawn_target):
            return
        for i, (start, end) in enumerate(self.edges):
            self.lines[i] = p.addUserDebugLine(
                self.target[start], self.target[end], [1.0, 0.42, 0.05], lineWidth=3,
                replaceItemUniqueId=self.lines[i], physicsClientId=self.client)
        self._drawn_target = self.target

    def update(self, q_full, target, status, control_state, sent_count, title=None, controls=None):
        if q_full is not None:
            if target is not None:
                target = np.asarray(target, dtype=float)
                if target.shape not in ((16, 3), (21, 3)) or not np.isfinite(target).all():
                    raise ValueError("Viewer requires 16 Custom points or Custom16 plus 5 observed distal targets")
            self.set_pose(q_full)
            edges = self.base_edges + TIP_EDGES if target is not None and len(target) == 21 else self.base_edges
            if edges != self.edges:
                for item in self.lines:
                    if item >= 0:
                        self.p.removeUserDebugItem(item, physicsClientId=self.client)
                self.edges = edges
                self.lines = [-1] * len(edges)
                self._drawn_target = None
            self.target = None if target is None else target.copy()
            self.has_pose = True
        else:
            self.target = None
        self._draw_target()
        pose_status = status if q_full is not None else (
            f"{status} | holding last pose" if self.has_pose else f"{status} | rest pose")
        default_title = ("Custom16 + observed terminal targets (orange) + URDF"
                         if self.target is not None and len(self.target) == 21 else "Custom target (orange) + LinkerHand URDF (IK)")
        labels = [title or default_title,
                  pose_status, controls or f"{control_state} | SDK calls: {sent_count} | B: skeleton | R: view"]
        for i, label in enumerate(labels):
            if label == self._last_labels[i]:
                continue
            self.text[i] = self.p.addUserDebugText(
                label, [0, -0.15, 0.32 - i * 0.018], textSize=1.05,
                textColorRGB=[0.12, 0.16, 0.22], replaceItemUniqueId=self.text[i],
                physicsClientId=self.client)
            self._last_labels[i] = label

    def handle_keys(self):
        p = self.p
        keys = p.getKeyboardEvents(physicsClientId=self.client)
        self._handle_mouse(keys)
        if keys.get(ord("r"), 0) & p.KEY_WAS_TRIGGERED:
            self.reset_camera()
        if keys.get(ord("b"), 0) & p.KEY_WAS_TRIGGERED:
            self.target_visible = not self.target_visible
            self._draw_target()
        return keys

    def connected(self):
        return bool(self.p.isConnected(self.client))

    def close(self):
        if self.connected():
            self.p.disconnect(self.client)


def _viewer_process(urdf_path, joint_names, edges, updates, stop, messages, urdf_only=False,
                    rest_pose=None, labels=None):
    scene = None
    try:
        scene = URDFScene(urdf_path, joint_names, edges, gui=True, shadows=False, rest_pose=rest_pose)
        if labels is None:
            labels = {'title': 'dex-retargeting + L20 URDF', 'controls': 'URDF only | R: reset view'} if urdf_only else {}
        scene.update(None, None, "Waiting for left hand", "PREVIEW", 0, **labels)
        messages.send("URDF viewer ready: left drag rotates (no Alt needed), wheel zooms; "
                      + ('URDF only, R resets view.' if urdf_only else 'B toggles skeleton, R resets view.'))
        last_status_time = float("-inf")
        status_key = None
        while not stop.is_set() and scene.connected():
            try:
                latest = updates.get_nowait()
            except Empty:
                latest = None
            if latest is not None:
                # Update the mesh every packet, but throttle changing diagnostics.
                # Tracking loss and arm/pause transitions are shown immediately.
                now = time.monotonic()
                key = latest['control_state'], latest['q_full'] is not None
                if key != status_key or now - last_status_time >= .2:
                    status_text = latest['status']
                    sent_count = latest['sent_count']
                    status_key = key
                    last_status_time = now
                if urdf_only:
                    labels['controls'] = f"{latest['control_state']} | SDK calls: {sent_count} | R: view"
                latest['status'] = status_text
                latest['sent_count'] = sent_count
                scene.update(**latest, **labels)
            scene.handle_keys()
            if latest is None:
                stop.wait(0.005)
    except Exception as exc:
        messages.send(f"URDF viewer stopped: {exc}. Camera/control can continue; --no-urdf-view disables it.")
    finally:
        if scene is not None:
            scene.close()
        messages.close()


class VirtualHandViewer:
    def __init__(self, urdf_path, joint_names, edges, urdf_only=False, *, rest_pose=None, labels=None):
        # Spawn gives the renderer its own OpenGL context without inheriting CAN
        # handles, camera devices, or the SDK's receiver threads.
        context = mp.get_context("spawn")
        self.updates = context.Queue(maxsize=1)
        self.stop = context.Event()
        self.messages, writer = context.Pipe(duplex=False)
        self.urdf_only = urdf_only
        self.process = context.Process(target=_viewer_process,
                                       args=(str(urdf_path), joint_names, edges, self.updates, self.stop, writer,
                                             urdf_only, rest_pose, labels),
                                       name="uhm-urdf-view", daemon=True)
        self.process.start()
        writer.close()

    def update(self, result, status, control_state, sent_count):
        try:
            while self.messages.poll():
                print(self.messages.recv(), flush=True)
        except EOFError:
            pass
        if not self.process.is_alive():
            return
        target = None if result is None or self.urdf_only else result.get('target_robot21_m', result.get('target_robot_m'))
        packet = {"q_full": None if result is None else result["q_full"].tolist(),
                  "target": None if target is None else target.tolist(),
                  "status": status, "control_state": control_state, "sent_count": sent_count}
        # Keep only the newest pose. Rendering must never block the control loop.
        try:
            self.updates.put_nowait(packet)
        except Full:
            try:
                self.updates.get_nowait()
            except Empty:
                pass
            try:
                self.updates.put_nowait(packet)
            except Full:
                pass

    def close(self):
        self.stop.set()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1)
        self.updates.cancel_join_thread()
        self.updates.close()
        self.messages.close()
