"""Camera preview with the G20 target pose in SDK channel order."""
import textwrap

import cv2
import numpy as np

from .hardware import G20_JOINTS


CUSTOM_VIEWS = ("Oblique", "Side", "Palm")


def render_custom_preview(points, edges, status="", state="PREVIEW", view=0):
    """Project the Custom16 decoder output in its palm frame, without a URDF."""
    size = 540
    canvas = np.full((size, size, 3), (253, 251, 247), dtype=np.uint8)
    ink = (143, 103, 33)
    cv2.putText(canvas, f"Custom16 | {CUSTOM_VIEWS[view]}    V: change view    Q/Esc: quit",
                (24, size - 18), cv2.FONT_HERSHEY_SIMPLEX, .48, ink, 1, cv2.LINE_AA)
    if state != "PREVIEW":
        cv2.putText(canvas, state, (24, 30), cv2.FONT_HERSHEY_SIMPLEX, .65,
                    (15, 65, 160) if state == "ARMED" else ink, 2, cv2.LINE_AA)
    if points is None:
        cv2.putText(canvas, (status or "Waiting for left hand")[:60], (24, size // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, .53, ink, 1, cv2.LINE_AA)
        return canvas

    # Look obliquely across the palm so out-of-plane flexion stays visible.
    points = points - points[0]
    theta = np.deg2rad((50, 90, 0)[view])
    forward, lateral, depth = points.T
    projected = np.column_stack((-np.cos(theta) * lateral + np.sin(theta) * depth,
                                 -forward))
    origin = np.array([size // 2, size - 89])
    # Fixed metres-to-pixels scale unless a pose would run past the margins.
    lower_extent = np.maximum(-projected.min(axis=0), 1e-9)
    upper_extent = np.maximum(projected.max(axis=0), 1e-9)
    scale = min(1550, ((origin - [24, 52]) / lower_extent).min(),
                (([size - 24, size - 53] - origin) / upper_extent).min())
    xy = np.rint(projected * scale + origin).astype(int)
    for parent, child in edges:
        cv2.line(canvas, tuple(xy[parent]), tuple(xy[child]), ink, 3, cv2.LINE_AA)
    for x, y in xy:
        cv2.circle(canvas, (x, y), 5, ink, -1, cv2.LINE_AA)
    return canvas


def render_preview(camera_image, state, status, command=None, angles=None, mapping_label=None, *, joint_names=None):
    """Show current valid targets; unavailable frames have no cached command."""
    inspire_preview = joint_names is not None
    joint_names = joint_names if inspire_preview else G20_JOINTS
    show_commands = not inspire_preview or state != "PREVIEW"
    height, width = camera_image.shape[:2]
    if height < 636:
        # Fill the panel height without stretching the landmarks or cropping the hand.
        width = round(width * 636 / height)
        height = 636
        camera_image = cv2.resize(camera_image, (width, height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((height, width + 500, 3), (26, 26, 26), dtype=np.uint8)
    canvas[:, :width] = camera_image
    panel = canvas[:, width:]
    foreground = (225, 225, 225)
    has_target = angles is not None if inspire_preview else command is not None
    accent = (90, 220, 130) if has_target else (70, 190, 240)

    def label(text, x, y, color=foreground, scale=0.46):
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, 1, cv2.LINE_AA)

    robot = "INSPIRE RH56E2" if inspire_preview else "G20"
    label(f"LEFT {robot} | {state}", 16, 28, accent, 0.65)
    label(mapping_label or "L20 left angle table | TARGET pose (0..255)", 16, 52)
    for i, line in enumerate(textwrap.wrap(status, width=55)[:2]):
        label(line, 16, 77 + i * 19, accent)
    label("DOF" if inspire_preview else "CH", 16, 124)
    label("JOINT", 60, 124)
    label("URDF rad", 312, 124)
    if show_commands:
        label("TARGET" if inspire_preview else "CMD", 412 if inspire_preview else 422, 124)
    for index, joint in enumerate(joint_names):
        y = 153 + index * 21
        if index % 2 == 0:
            cv2.rectangle(panel, (8, y - 15), (490, y + 5), (38, 38, 38), -1)
        color = foreground if joint else (155, 155, 155)
        label(f"{index:02d}", 16, y, color)
        label(joint or "reserved", 60, y, color)
        radians = f"{angles[joint]: .3f}" if has_target and angles is not None and joint else "--"
        label(radians, 312, y, color)
        if show_commands:
            width = 4 if inspire_preview else 3
            label(f"{command[index]:{width}d}" if command is not None else " --",
                  412 if inspire_preview else 422, y, accent)
    if inspire_preview:
        label("Space: arm/pause | Q / Esc: quit" if show_commands else "Q / Esc: quit", 16, 614)
    elif state == "PREVIEW":
        label("No CAN connection. Values are target commands.", 16, 588)
        label("P: snapshot | Q / Esc: quit", 16, 614)
    else:
        label("CMD includes enabled target stabilization.", 16, 588)
        label("Space: arm/pause | P: snapshot | Q: quit", 16, 614)
    return canvas
