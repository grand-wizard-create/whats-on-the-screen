"""Test doubles, motion checks and the sandbox for What's on the Screen?.

``main.py`` is loaded by path. Every test runs with HOME, MONOROBOT_HOME and the app's data folder in its
own temp folder, no token or key from the real environment, and the sim-only interlock on (no serial port,
no USB watcher, no real camera). Pictures are drawn; the model is the SDK's stand-in OpenRouter on
127.0.0.1 (``monorobot.sdk.testing.openrouter.StandIn``), reached with a made-up key.

``FakeArm`` keeps a joint state and records every target the app commands, in order; ``assert_motion_ok``
checks them (no target over 3 degrees from the last, at most 34 degrees a second, inside the envelope and
the URDF limits, never ``move_joints`` on an SO-101, the gripper never snapping).

Run with the engine's Python, from the app folder: ``"$MR/.venv/bin/python" -m pytest tests -q``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

APP_DIR = Path(__file__).resolve().parents[1]
APP_CLASS = "WhatsOnTheScreen"
SO101 = "hf_so101_follower"
ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
REST_DEG: tuple[float, ...] = (0.0, -98.0, 94.0, -94.0, 0.0)     # the follower's folded rest pose
FAKE_KEY = "sk-or-v1-" + "0d1e" * 16                            # made up: the stand-in checks it
EPS = 1e-6

TOKEN_VARS = ("MONOROBOT_GITHUB_TOKEN", "MONOROBOT_SIGNING_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN",
              "OPENROUTER_API_KEY", "MONOROBOT_API_KEYS", "MONOROBOT_RUN_INPUT", "MONOROBOT_MODELS_URL",
              "MONOROBOT_TEST_SEAMS")
SIM_ONLY_SWITCHES = {"MONOROBOT_SIM_ONLY": "1", "MONOROBOT_USB_WATCH": "0", "MONOROBOT_FAKE_CAMERAS": "0"}
SIM_SPEEDUP = 4.0


def load_main() -> ModuleType:
    name = f"{APP_DIR.name.replace('-', '_')}_main"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, APP_DIR / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def main() -> ModuleType:
    pytest.importorskip("monorobot.sdk.motion")
    pytest.importorskip("monorobot.sdk.models")
    return load_main()


@pytest.fixture(autouse=True)
def _sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """HOME, MONOROBOT_HOME and MONOROBOT_APP_DATA inside the test's temp folder, checked before the test runs."""
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    data = tmp_path / "app-data"
    data.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MONOROBOT_HOME", str(tmp_path / "monorobot-home"))
    monkeypatch.setenv("MONOROBOT_APP_DATA", str(data))
    for name in ("HOME", "MONOROBOT_HOME", "MONOROBOT_APP_DATA"):
        assert Path(os.environ[name]).resolve().is_relative_to(tmp_path.resolve()), f"{name} is outside the temp folder"
    assert Path.home().resolve().is_relative_to(tmp_path.resolve())
    for name in TOKEN_VARS:
        monkeypatch.delenv(name, raising=False)
    for name, value in SIM_ONLY_SWITCHES.items():
        monkeypatch.setenv(name, value)
    return data


@pytest.fixture
def data_dir(_sandbox: Path) -> Path:
    return _sandbox


@pytest.fixture
def fake_key(monkeypatch: pytest.MonkeyPatch) -> str:
    """A made-up key handed over the way serve does: the slot in MONOROBOT_API_KEYS, the value in its variable."""
    monkeypatch.setenv("MONOROBOT_API_KEYS", json.dumps({"model": {"provider": "openrouter",
                                                                   "env": "OPENROUTER_API_KEY"}}))
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    return FAKE_KEY


# --------------------------------------------------------------------------- doubles


def screen_picture(n: int = 0, *, shade: int = 60, width: int = 160, height: int = 90) -> np.ndarray:
    """A drawn picture: a bright 'screen' rectangle with a few dark 'text' bars on a darker room."""
    frame = np.full((height, width, 3), shade, dtype=np.uint8)
    frame[15:75, 30:130] = (220, 225, 230)
    for row in range(25, 70, 10):
        frame[row:row + 4, 40:40 + 60 + (row % 3) * 10] = (30, 30, 40)
    frame[0, 0] = n % 256
    return frame


class FakeCamera:
    """A camera in its own process: ``latest_frame()`` gives ``(frame, seq)``, a new numbered frame per read.

    ``scene(n)`` draws frame ``n``; ``follow`` (an arm) makes the picture's brightness follow the arm's pose,
    as a wrist camera's does.
    """

    def __init__(self, scene: Callable[[int], np.ndarray] | None = None, *, follow: Any = None) -> None:
        self.scene = scene or (lambda n: screen_picture(n))
        self.follow = follow
        self.reads = 0

    def latest_frame(self) -> tuple[np.ndarray | None, int]:
        frame = self.scene(self.reads)
        if self.follow is not None:
            shade = int(abs(self.follow.joints_deg[3]) + abs(self.follow.joints_deg[1])) % 200 + 20
            frame = screen_picture(self.reads, shade=shade)
        self.reads += 1
        return frame, self.reads


class FakeArm:
    """An SO-101 follower double: keeps a joint state and records every commanded target, in order.

    ``targets`` holds ``(method, joints_deg, gripper, label)``; ``label()`` names the app's phase at each command.
    """

    def __init__(self, start_deg: tuple[float, ...] = REST_DEG, gripper: float = 0.0, *,
                 devices: dict[str, Any] | None = None) -> None:
        self.start_deg = [float(v) for v in start_deg]
        self.joints_deg = list(self.start_deg)
        self.start_gripper = float(gripper)
        self.gripper = float(gripper)
        self.devices: dict[str, Any] = dict(devices or {})
        self.targets: list[tuple[str, list[float], float | None, str]] = []
        self.label: Callable[[], str] = lambda: ""
        self.refuse = False

    def get_joint_positions(self) -> list[float]:
        return [math.radians(v) for v in self.joints_deg]

    def gripper_get_width(self) -> float:
        return self.gripper

    def send_teleop_action(self, arm_joints_rad: list[float], gripper_width: float) -> bool:
        assert len(arm_joints_rad) == 5, arm_joints_rad
        assert 0.0 <= gripper_width <= 1.0, gripper_width
        if self.refuse:
            return False
        self.targets.append(("send_teleop_action", [math.degrees(v) for v in arm_joints_rad], float(gripper_width),
                             self.label()))
        self.joints_deg = [math.degrees(v) for v in arm_joints_rad]
        self.gripper = float(gripper_width)
        return True

    def move_joints(self, joints: list[float], speed: float = 0.5, **kwargs: Any) -> bool:
        self.targets.append(("move_joints", [math.degrees(v) for v in joints], None, self.label()))
        return True


class FakeInbox:
    """What the person types, handed to the app's ``poll()``."""

    def __init__(self) -> None:
        self.waiting: list[Any] = []
        self.seq = 0

    def say(self, text: str) -> None:
        from monorobot.sdk.inbox import Message

        self.seq += 1
        self.waiting.append(Message(seq=self.seq, text=text, kind="text", at=time.time()))

    def poll(self) -> list[Any]:
        out, self.waiting = self.waiting, []
        return out


# --------------------------------------------------------------------------- the app on a fake arm


class Rig:
    """The app on a ``FakeArm`` with a ``FakeCamera`` and a ``FakeInbox``, stepped tick by tick.

    ``models_url`` points the real SDK model client at a stand-in; ``rehearse`` writes the setting.
    """

    def __init__(self, main: ModuleType, data_dir: Path, *, models_url: str | None = None,
                 settings: dict[str, Any] | None = None, camera: Any = "follow", robot_type: str = SO101,
                 start_deg: tuple[float, ...] = REST_DEG) -> None:
        from monorobot.sdk.app_config import AppConfig

        if settings:
            (data_dir / "settings.json").write_text(json.dumps(settings))
        self.arm = FakeArm(start_deg)
        if camera == "follow":
            camera = FakeCamera(follow=self.arm)
        if camera is not None:
            self.arm.devices["wrist"] = camera
        self.camera = camera
        self.inbox = FakeInbox()
        config = AppConfig.load(APP_DIR / "robot.yaml")
        config.robot.type = robot_type
        self.app = getattr(main, APP_CLASS)(config)
        self.app.robot = self.arm
        self.app.models_url = models_url
        self.app.make_inbox = lambda: self.inbox
        self.arm.label = lambda: getattr(self.app, "phase", "")
        self.data_dir = data_dir
        self.set_up = False

    def setup(self) -> None:
        self.app.setup()
        self.set_up = True

    def tick(self) -> None:
        if not self.set_up:
            self.setup()
        pending = getattr(self.app, "pending", None)
        deadline = time.monotonic() + 15.0
        while pending is not None and not pending.done() and time.monotonic() < deadline:
            time.sleep(0.002)    # a model call in flight: real time passes, the app's ticks don't
        self.app.loop()
        self.app.tick += 1

    def run(self, until: Callable[[Rig], bool], *, limit: int = 3000) -> int:
        for n in range(limit):
            if self.set_up and until(self):
                return n
            self.tick()
        raise AssertionError(f"not done after {limit} ticks; phase {getattr(self.app, 'phase', None)}, "
                             f"outcomes {getattr(self.app, 'outcomes', None)}")

    def idle(self) -> bool:
        app = self.app
        return app.phase == "ready" and app.motion is None and app.pending is None and not app.queue

    def ask(self, text: str) -> str:
        """Types ``text`` once the app is idle, runs until the question is over and the arm still; its outcome."""
        self.run(lambda r: r.idle())
        before = len(self.app.outcomes)
        self.inbox.say(text)
        self.run(lambda r: len(r.app.outcomes) > before and r.idle())
        return self.app.outcomes[-1]

    def at_view(self) -> bool:
        return all(abs(a - b) < 1e-6 for a, b in zip(self.arm.joints_deg, self.app.view, strict=True))

    def runs(self) -> list[Path]:
        return sorted((self.data_dir / "runs").glob("*")) if (self.data_dir / "runs").exists() else []


# --------------------------------------------------------------------------- the motion rules


def urdf_limits_deg() -> list[tuple[float, float]]:
    from monorobot.sdk.kinematics.so101 import urdf_path

    limits: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(urdf_path()).getroot().iter("joint"):
        limit = joint.find("limit")
        if joint.get("name") in ARM_JOINTS and limit is not None:
            limits[joint.get("name", "")] = (math.degrees(float(limit.get("lower", "0"))),
                                             math.degrees(float(limit.get("upper", "0"))))
    return [limits[name] for name in ARM_JOINTS]


def _outside_by(joints: list[float], limits: list[tuple[float, float]]) -> list[float]:
    return [max(lo - v, v - hi, 0.0) for v, (lo, hi) in zip(joints, limits, strict=True)]


def assert_motion_ok(arm: FakeArm, rate_hz: float, *, deg_per_s: float = 34.0) -> None:
    """Every target the app commanded: at most ``deg_per_s / rate_hz`` (and 3 degrees) from the last, inside
    the envelope (or, leaving the start pose, never further out) and the URDF limits, never ``move_joints``,
    the gripper in [0, 1] and never snapping."""
    from monorobot.hal.adapters.hf_so101.follower import SO101FollowerAdapter
    from monorobot.hal.safety import SafetyMonitor
    from monorobot.sdk.kinematics.so101 import ENVELOPE_DEG

    assert arm.targets, "the app commanded nothing"
    assert {m for m, *_ in arm.targets} == {"send_teleop_action"}, "move_joints was called on an SO-101"
    monitor = SafetyMonitor.for_adapter(SO101FollowerAdapter)
    envelope = list(ENVELOPE_DEG.values())
    urdf = urdf_limits_deg()
    step = min(3.0, deg_per_s / rate_hz)
    prev, prev_gripper = arm.start_deg, arm.start_gripper
    for i, (_m, joints, gripper, label) in enumerate(arm.targets):
        for a, b in zip(prev, joints, strict=True):
            assert abs(b - a) <= step + EPS, f"target {i} ({label}): a joint moves {abs(b - a):.3f} degrees in a tick"
        out, prev_out = _outside_by(joints, envelope), _outside_by(prev, envelope)
        if any(o > EPS for o in out):
            assert all(o <= p + EPS for o, p in zip(out, prev_out, strict=True)), f"target {i} ({label}) goes out"
        assert not any(o > EPS for o in _outside_by(joints, urdf)), f"target {i} ({label}): past the URDF limits"
        monitor.validate_call("move_joints", [[math.radians(v) for v in joints]], {})
        assert gripper is not None and 0.0 <= gripper <= 1.0
        assert abs(gripper - prev_gripper) <= 1.0 / rate_hz + EPS, f"target {i}: the gripper snaps"
        prev, prev_gripper = joints, gripper


# --------------------------------------------------------------------------- build


def built_manifest(tmp_path: Path) -> tuple[dict[str, Any], list[str], Path]:
    """Run ``monorobot build`` on a copy of the app folder, in a sandbox home with no tokens; the package's
    manifest, its member names and its path."""
    copy = tmp_path / "build" / APP_DIR.name
    shutil.copytree(APP_DIR, copy, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__", ".pytest_cache",
                                                                  ".ruff_cache", ".venv"))
    home = tmp_path / "build-home"
    (home / "gh").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update({"HOME": str(home), "MONOROBOT_HOME": str(home / ".monorobot"), "GH_CONFIG_DIR": str(home / "gh")})
    env.update(SIM_ONLY_SWITCHES)
    for name in ("HOME", "MONOROBOT_HOME"):
        assert Path(env[name]).resolve().is_relative_to(tmp_path.resolve())
    out = tmp_path / "build" / "out"
    proc = subprocess.run([sys.executable, "-m", "monorobot", "build", str(copy), "--out-dir", str(out)],
                          cwd=copy, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    packages = list(out.glob("*.mrbot"))
    assert len(packages) == 1, packages
    with tarfile.open(packages[0], "r:gz") as tar:
        names = tar.getnames()
        member = tar.extractfile("manifest.json")
        assert member is not None
        manifest = json.loads(member.read())
    return manifest, names, packages[0]
