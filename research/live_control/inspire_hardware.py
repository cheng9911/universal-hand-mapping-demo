"""RH56E2 position conversion and a persistent confirmed SocketCAN session."""

import os
from pathlib import Path
import select
import socket
import subprocess
import threading
import time

import numpy as np

JOINTS = (
    "thumb_proximal_yaw_joint", "thumb_proximal_pitch_joint",
    "index_proximal_joint", "middle_proximal_joint", "ring_proximal_joint", "pinky_proximal_joint",
)
CHANNELS = ("thumb-rot", "thumb", "index", "middle", "ring", "pinky")


def validate_positions(values):
    ticks = np.asarray(values, dtype=float)
    if (ticks.shape != (6,) or not np.isfinite(ticks).all()
            or np.any(ticks != np.rint(ticks)) or np.any(ticks < 0) or np.any(ticks > 1000)):
        raise ValueError("Expected six integer RH56E2 positions within 0..1000")
    return ticks.astype(int).tolist()


class InspirePositionMap:
    def __init__(self, robot, endpoints):
        if set(robot.active) != set(JOINTS) or set(endpoints) != set(JOINTS):
            raise ValueError("RH56E2 mapping must define all six Inspire actuator joints")
        order = [robot.active.index(name) for name in JOINTS]
        self.lower, self.upper = robot.lo[order], robot.hi[order]
        ticks = np.asarray([endpoints[name] for name in JOINTS], dtype=float)
        if ticks.shape != (6, 2):
            raise ValueError("Each RH56E2 joint needs two device position endpoints")
        self.at_lower = np.asarray(validate_positions(ticks[:, 0]))
        self.span = np.asarray(validate_positions(ticks[:, 1])) - self.at_lower
        if np.any(self.span == 0):
            raise ValueError("RH56E2 device position endpoints must differ")

    def convert(self, angles):
        radians = np.asarray([angles[name] for name in JOINTS], dtype=float)
        if not np.isfinite(radians).all():
            raise ValueError("Nonfinite Inspire joint angles")
        fraction = np.clip((radians - self.lower) / (self.upper - self.lower), 0., 1.)
        return validate_positions(np.rint(self.at_lower + self.span * fraction))

    def inverse(self, positions):
        ticks = np.asarray(validate_positions(positions))
        fraction = np.clip((ticks - self.at_lower) / self.span, 0., 1.)
        return dict(zip(JOINTS, (self.lower + (self.upper - self.lower) * fraction).tolist()))


class RH56E2Session:
    def __init__(self, binary, interface, device_id):
        binary = Path(binary).resolve()
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise FileNotFoundError(f"Cannot run RH56E2 driver {binary}; build it with CMake")
        try:
            socket.if_nametoindex(interface)
        except OSError as exc:
            raise RuntimeError(f"CAN interface {interface!r} is not present; connect and configure USB-CAN first") from exc
        self.process = subprocess.Popen(
            [str(binary), "--interface", interface, "--id", str(device_id),
             "--timeout-ms", "50", "--total-timeout-ms", "180", "session"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
            start_new_session=True,
        )
        self._pending = b""
        self._lock = threading.Lock()
        self._last_fault_check = float("-inf")
        try:
            if self._readline() != "READY 1":
                raise RuntimeError("RH56E2 session protocol mismatch; rebuild the driver")
        except BaseException:
            self.close()
            raise

    def _readline(self, timeout=.55):
        deadline = time.monotonic() + timeout
        fd = self.process.stdout.fileno()
        while b"\n" not in self._pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
                raise RuntimeError("RH56E2 driver reply timed out")
            chunk = os.read(fd, 4096)
            if not chunk:
                raise RuntimeError("RH56E2 driver exited; check the CAN interface and device")
            self._pending += chunk
        line, self._pending = self._pending.split(b"\n", 1)
        return line.decode("ascii", errors="replace")

    def _request(self, *parts, timeout=.55):
        with self._lock:
            try:
                self.process.stdin.write((" ".join(map(str, parts)) + "\n").encode("ascii"))
            except BrokenPipeError as exc:
                raise RuntimeError("RH56E2 session is closed") from exc
            response = self._readline(timeout)
        if response.startswith("ERR "):
            raise RuntimeError(response[4:])
        fields = response.split()
        if not fields or fields[0] != "OK":
            raise RuntimeError(f"Unexpected RH56E2 driver reply: {response!r}")
        return fields[1:]

    def state(self):
        return validate_positions([int(value) for value in self._request("read")])

    def faults(self):
        values = [int(value) for value in self._request("faults")]
        if len(values) != 6 or any(not 0 <= value <= 255 for value in values):
            raise RuntimeError("Invalid RH56E2 fault reply")
        return values

    def require_no_faults(self):
        active = [f"{channel}={code}" for channel, code in zip(CHANNELS, self.faults()) if code]
        if active:
            raise RuntimeError("RH56E2 device fault: " + ", ".join(active))
        self._last_fault_check = time.monotonic()

    def set_speed(self, speed):
        self._request("speed", speed, timeout=2.25)

    def send(self, command):
        positions = validate_positions(command)
        if time.monotonic() - self._last_fault_check >= .5:
            self.require_no_faults()
        self._request("position", *positions)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=.65)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()
