"""G20 command calibration and a lazy SDK adapter; no bus opens on import."""
import importlib
import hashlib
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import yaml

# G20 CMD_MAP order from the user's SDK; last five channels drive the distal
# chains. The URDF independently controls PIP/MCP and applies DIP/IP mimic.
G20_JOINTS = ["thumb_cmc_pitch", "index_mcp_pitch", "middle_mcp_pitch", "ring_mcp_pitch", "pinky_mcp_pitch",
              "thumb_cmc_roll", "index_mcp_roll", "middle_mcp_roll", "ring_mcp_roll", "pinky_mcp_roll",
              "thumb_cmc_yaw", None, None, None, None, "thumb_mcp", "index_pip", "middle_pip", "ring_pip", "pinky_pip"]


def urdf_transform(channel):
    """SDK-table angle = scale * URDF angle + offset, in radians."""
    scale = channel.get("urdf_scale", channel.get("urdf_sign", 1))
    offset = channel.get("urdf_offset_rad", 0.0)
    if (not isinstance(scale, (int, float)) or not isinstance(offset, (int, float))
            or not np.isfinite([scale, offset]).all() or abs(scale) < 1e-8):
        raise ValueError(f"Invalid URDF-to-SDK affine transform for {channel['joint']}")
    if "urdf_scale" in channel and "urdf_sign" in channel:
        raise ValueError("Use urdf_scale or the legacy urdf_sign field, not both")
    if "urdf_sign" in channel and channel['urdf_sign'] not in (-1,1):
        raise ValueError('Legacy urdf_sign must be +1 or -1; use urdf_scale for fitted gains')
    return float(scale), float(offset)


class G20Calibration:
    def __init__(self, filename, *, require_decoder_assets=True):
        self.filename = Path(filename)
        self.require_decoder_assets = require_decoder_assets
        self.config = yaml.safe_load(self.filename.read_text())
        cfg = self.config
        bindings = cfg.get('model_bindings', {})
        project = Path(__file__).resolve().parents[1]
        reference = Path(cfg.get('urdf_reference', 'left/linkerhand_l20_left.urdf'))
        paths = {'urdf_sha256': reference if reference.is_absolute() else project / reference,
                 'sdk_table_sha256': Path(cfg.get('source', ''))}
        assets = cfg.get('runtime_assets', {})
        for name in (('model', 'skeleton') if require_decoder_assets else ()):
            if name in assets:
                filename = Path(assets[name])
                paths[name + '_sha256'] = filename if filename.is_absolute() else project / filename
        for key, filename in paths.items():
            if key in bindings and (not filename.is_file() or hashlib.sha256(filename.read_bytes()).hexdigest() != bindings[key]):
                raise ValueError(f'Calibration source changed: {key}; audit and refit against the selected URDF/table')
        if cfg.get("hand_joint") != "G20" or cfg.get("hand_type") != "left":
            raise ValueError("This pipeline requires a left G20 calibration")
        self.status = cfg.get("calibration_status")
        if self.status == 'urdf_range_hardware_trial' and not {'urdf_sha256','sdk_table_sha256'} <= bindings.keys():
            raise ValueError('Range hardware trial requires fingerprints of the URDF and selected SDK L20 table')
        if self.status == 'sdk_angle_model_hardware_trial':
            if not {'model', 'skeleton'} <= assets.keys() or not set(paths) <= bindings.keys():
                raise ValueError('SDK angle hardware trial requires a complete fingerprinted URDF/model/skeleton/SDK bundle')
        self.usable = self.status in {"measured_on_this_hand", "sdk_l20_user_selected", "urdf_range_hardware_trial", "sdk_angle_model_hardware_trial"}
        self.channels = cfg.get("channels", [])
        if len(self.channels) != 20:
            raise ValueError("G20 calibration must contain exactly 20 channels")
        for index, (joint, channel) in enumerate(zip(G20_JOINTS, self.channels)):
            if channel.get("index") != index or channel.get("joint") != joint:
                raise ValueError(f"Wrong G20 channel order at index {index}")
            if joint is None:
                if channel.get("fixed") != 255:
                    raise ValueError("Reserved G20 channels must remain 255")
                continue
            urdf_transform(channel)
            if "urdf_valid_range" in channel:
                valid = np.asarray(channel["urdf_valid_range"], dtype=float)
                if valid.shape != (2,) or not np.isfinite(valid).all() or valid[0] >= valid[1]:
                    raise ValueError(f"Invalid measured URDF interval for {joint}")
            radians = np.asarray(channel["radians"], dtype=float)
            commands = np.asarray(channel["commands"], dtype=float)
            if (radians.ndim != 1 or len(radians) < 2 or radians.shape != commands.shape
                    or not np.isfinite(radians).all() or not np.isfinite(commands).all()
                    or np.any(np.diff(radians) <= 0) or np.any(commands < 0) or np.any(commands > 255)):
                raise ValueError(f"Invalid calibration samples for {joint}")
            differences = np.diff(commands)
            if not (np.all(differences > 0) or np.all(differences < 0)):
                raise ValueError(f"Command calibration must be strictly monotonic: {joint}")

    def require_usable(self):
        if not self.usable:
            raise ValueError("Use the selected SDK L20 mapping, explicit range hardware-trial profile or measured G20 calibration with --send")

    def runtime_paths(self, model=None):
        """Resolve a declared bundle as a unit, retaining historical defaults."""
        project = Path(__file__).resolve().parents[1]
        declared = self.config.get('runtime_assets', {})
        def resolve(value):
            path = Path(value).expanduser()
            return (path if path.is_absolute() else project / path).resolve()
        result = {'urdf': resolve(self.config.get('urdf_reference', 'left/linkerhand_l20_left.urdf')),
                  'skeleton': resolve(declared.get('skeleton', 'artifacts/custom_mano_left_skeleton.npz')),
                  'model': resolve(declared.get('model', 'artifacts/raw_skeleton_shared_to_custom.npz'))}
        if model is not None:
            override = Path(model).expanduser().resolve()
            if 'model' in declared and hashlib.sha256(override.read_bytes()).hexdigest() != self.config['model_bindings']['model_sha256']:
                raise ValueError('The --model override does not match this runtime bundle')
            result['model'] = override
        return result

    def convert(self, angles):
        result = np.full(20, 255, dtype=np.int32)
        for channel in self.channels:
            if channel["joint"] is None:
                continue
            angle = angles[channel["joint"]]
            if not np.isfinite(angle):
                raise ValueError("Nonfinite actuator angle")
            # The SDK table's angle convention need not match this URDF's axis.
            if "urdf_valid_range" in channel:
                angle = np.clip(angle, *channel["urdf_valid_range"])
            scale, offset = urdf_transform(channel)
            angle = scale * angle + offset
            result[channel["index"]] = int(np.rint(np.interp(angle, channel["radians"], channel["commands"])))
        return result.tolist()

    def inverse(self, command):
        values = validate_command(command)
        result = {}
        for channel in self.channels:
            if channel["joint"] is None:
                continue
            x = np.asarray(channel["commands"])
            y = np.asarray(channel["radians"])
            if x[-1] < x[0]:
                x, y = x[::-1], y[::-1]
            sdk_angle = float(np.interp(values[channel["index"]], x, y))
            scale, offset = urdf_transform(channel)
            result[channel["joint"]] = (sdk_angle - offset) / scale
        return result

    def constrain(self, robot):
        if self.config.get('runtime_assets'):
            paths = [('urdf', robot.urdf_path)]
            if self.require_decoder_assets:
                paths.append(('skeleton', robot.skeleton_path))
            for name, path in paths:
                expected = self.config.get('model_bindings', {}).get(name + '_sha256')
                if expected is not None and hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Runtime {name} does not match the selected mapping bundle')
        for channel in self.channels:
            if channel["joint"] is not None:
                index = robot.active.index(channel["joint"])
                scale, offset = urdf_transform(channel)
                endpoints = (np.asarray(channel["radians"], dtype=float) - offset) / scale
                robot.lo[index] = max(robot.lo[index], float(endpoints.min()))
                robot.hi[index] = min(robot.hi[index], float(endpoints.max()))
                if "urdf_valid_range" in channel:
                    robot.lo[index] = max(robot.lo[index], channel["urdf_valid_range"][0])
                    robot.hi[index] = min(robot.hi[index], channel["urdf_valid_range"][1])
        if np.any(robot.lo >= robot.hi):
            raise ValueError("Calibration and URDF limits have no feasible intersection")


def validate_command(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (20,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 255):
        raise ValueError("Expected twenty finite G20 values within 0..255")
    if np.any(values != np.rint(values)):
        raise ValueError("G20 commands must be integers")
    if not np.all(values[11:15] == 255):
        raise ValueError("Reserved G20 channels must be 255")
    return values.astype(int).tolist()


class CommandLimiter:
    def __init__(self, measured, timestamp, units_per_second=60.0, *, validator=validate_command):
        if not np.isfinite(units_per_second) or units_per_second <= 0:
            raise ValueError("Command rate must be finite and positive")
        self.validate = validator
        self.current = np.array(self.validate(measured), dtype=float)
        if not np.isfinite(timestamp):
            raise ValueError("Invalid initial command timestamp")
        self.time = float(timestamp)
        self.rate = units_per_second

    def step(self, desired, timestamp):
        desired = np.array(self.validate(desired), dtype=float)
        if not np.isfinite(timestamp) or timestamp <= self.time:
            raise ValueError("Command timestamps must increase")
        delta = self.rate * min(timestamp - self.time, 0.1)
        self.current += np.clip(desired - self.current, -delta, delta)
        self.time = timestamp
        return self.validate(np.rint(self.current))


def sdk_root(path):
    root = Path(path).expanduser().resolve()
    if not (root / "LinkerHand/linker_hand_api.py").is_file():
        root = root / "linkerhand-python-sdk-main"
    if not (root / "LinkerHand/linker_hand_api.py").is_file():
        raise FileNotFoundError("Cannot find LinkerHand/linker_hand_api.py in SDK directory")
    return root


def load_sdk(path):
    root = sdk_root(path)
    sys.path.insert(0, str(root))
    module = importlib.import_module("LinkerHand.linker_hand_api")
    # Import, without instantiating either class or sending any CAN message.
    driver = importlib.import_module("core.can.linker_hand_g20_can")
    return module.LinkerHandApi, driver.LinkerHandG20Can


def require_can_up(channel):
    path = Path("/sys/class/net") / channel
    if not path.is_dir():
        raise RuntimeError(f"CAN interface {channel!r} is not present. Connect USB-CAN and configure the interface first.")
    if int((path / "type").read_text()) != 280:
        raise RuntimeError(f"{channel!r} is not a CAN interface")
    if not int((path / "flags").read_text(), 16) & 1:
        raise RuntimeError(f"CAN interface {channel!r} is down")


class G20SDK:
    def __init__(self, root, channel="can0"):
        self.api = None
        self._ownership = None
        require_can_up(channel)
        import fcntl
        import os
        import tempfile
        key = hashlib.sha256(channel.encode()).hexdigest()[:16]
        self._ownership = open(Path(tempfile.gettempdir()) / f"uhm-g20-{os.getuid()}-{key}.lock", "a")
        try:
            fcntl.flock(self._ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._ownership.close()
            self._ownership = None
            raise RuntimeError("Another project SDK controller owns this CAN interface; close it first")
        try:
            self._connect(root, channel)
        except BaseException:
            self.close()
            raise

    def _connect(self, root, channel):
        api_class, _ = load_sdk(root)
        helper = importlib.import_module("utils.open_can").OpenCan

        def existing_interface(_helper=None, interface=channel):
            require_can_up(interface)
            return True

        # The SDK auto-configures CAN via sudo and its settings password. Here
        # CAN must already be configured. Also handle valid operstate=unknown
        # by checking IFF_UP rather than the SDK's string-only operstate test.
        with patch.object(helper, "open_can", existing_interface), \
                patch.object(helper, "is_can_up_sysfs", existing_interface):
            self.api = api_class(hand_type="left", hand_joint="G20", can=channel)
        for owner in [self.api, self.api.hand]:
            owner.open_can.open_can = lambda interface=channel: existing_interface(interface=interface)
            owner.open_can.is_can_up_sysfs = lambda interface=channel: existing_interface(interface=interface)

    def state(self):
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                values = list(self.api.get_state())
                # Reserved feedback values are firmware-specific and unused.
                if len(values) == 20:
                    values[11:15] = [255] * 4
                    return validate_command(values)
            except (ValueError, TypeError, IndexError):
                pass
            time.sleep(0.05)
        raise RuntimeError("No complete G20 state feedback; cannot initialize motion from measured state")

    def send(self, values):
        self.api.finger_move(pose=validate_command(values))

    def close(self):
        try:
            if self.api is not None:
                hand = self.api.hand
                hand.running = False
                hand.receive_thread.join(timeout=1.2)
                hand.bus.shutdown()
                self.api = None
        finally:
            if self._ownership is not None:
                self._ownership.close()
                self._ownership = None
