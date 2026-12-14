"""Every pose and path the app can send, checked by the SDK's SO-101 planner on the engine's URDF."""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest
from conftest import REST_DEG, Rig

pytest.importorskip("monorobot.sdk.kinematics.so101")

from monorobot.sdk.kinematics.so101 import ENVELOPE_DEG, FLOOR_MM, PlanError, SO101Kinematics  # noqa: E402
from monorobot.sdk.motion import MotionRunner, top_deg_s  # noqa: E402


@pytest.fixture(scope="module")
def planner(main: ModuleType):
    return main.make_planner()


def test_the_planner_floor_has_the_camera_clearance(main: ModuleType, planner) -> None:
    assert planner.floor_mm == pytest.approx(FLOOR_MM + 50.0)


def test_the_view_pose_passes_the_planner(main: ModuleType, planner) -> None:
    planner.check_pose(main.VIEW_DEG, kind="view")
    for name, value in zip(main.JOINTS, main.VIEW_DEG, strict=True):
        lo, hi = ENVELOPE_DEG[name]
        assert lo + 5.0 <= value <= hi - 5.0, f"{name} is within 5 degrees of the envelope"


def test_the_view_pose_looks_forward_and_a_little_up(main: ModuleType) -> None:
    tip = SO101Kinematics().tip(main.VIEW_DEG)
    x, y, z = tip[:3, 3] * 1000.0
    direction = tip[:3, 2]
    elevation = math.degrees(math.asin(float(direction[2])))
    assert 240.0 <= x <= 300.0 and abs(y) < 1.0 and 240.0 <= z <= 300.0
    assert 10.0 <= elevation <= 20.0
    assert abs(float(direction[1])) < 1e-4


@pytest.mark.parametrize("verdict", ["YES", "NO"])
def test_every_gesture_pose_and_path_passes_the_planner(main: ModuleType, planner, verdict: str) -> None:
    segments = main.gesture_segments(main.VIEW_DEG, verdict)
    assert len(segments) == 2 * main.GESTURE_CYCLES + 1
    for seg in segments:
        planner.check_pose(seg.goal_deg, kind=seg.label)
    planner.check_motion(main.VIEW_DEG, segments, verdict)
    main.check_plans(planner, main.VIEW_DEG)


def test_the_nod_moves_only_the_wrist_and_the_shake_only_the_base(main: ModuleType) -> None:
    view = np.array(main.VIEW_DEG)
    nod = np.array([s.goal_deg for s in main.gesture_segments(main.VIEW_DEG, "YES")]) - view
    shake = np.array([s.goal_deg for s in main.gesture_segments(main.VIEW_DEG, "NO")]) - view
    assert set(np.flatnonzero(np.abs(nod).max(axis=0))) == {main.JOINTS.index("wrist_flex")}
    assert set(np.flatnonzero(np.abs(shake).max(axis=0))) == {main.JOINTS.index("shoulder_pan")}
    assert np.abs(nod).max() == pytest.approx(17.0) and np.abs(shake).max() == pytest.approx(20.0)
    assert math.radians(17.0) == pytest.approx(0.3, abs=0.01)
    assert math.radians(20.0) == pytest.approx(0.35, abs=0.01)
    assert all(s.gripper == main.GRIPPER == 0.1 for s in main.gesture_segments(main.VIEW_DEG, "YES"))


@pytest.mark.parametrize("verdict", ["YES", "NO"])
def test_a_gesture_takes_about_six_to_seven_seconds(main: ModuleType, verdict: str) -> None:
    rate = 30.0
    runner = MotionRunner(main.VIEW_DEG, main.GRIPPER, main.gesture_segments(main.VIEW_DEG, verdict), rate)
    ticks = 0
    while runner.step() is not None:
        ticks += 1
    assert 5.5 <= ticks / rate <= 7.5


def test_one_speed_for_every_move(main: ModuleType) -> None:
    speeds = {s.deg_per_s for v in ("YES", "NO") for s in main.gesture_segments(main.VIEW_DEG, v)}
    speeds |= {s.deg_per_s for s in main.rise_segments(main.VIEW_DEG)}
    assert speeds == {34.0}
    assert 34.0 <= top_deg_s(30.0)


def test_the_rise_from_the_rest_pose_passes_the_planner(main: ModuleType, planner) -> None:
    planner.check_start(REST_DEG, main.VIEW_DEG)
    planner.check_path(REST_DEG, main.VIEW_DEG, "rise")


def test_a_view_pose_into_the_table_is_refused_at_setup(main: ModuleType, data_dir) -> None:
    low = [0.0, 40.0, 60.0, 60.0, 0.0]          # leaning forward and down to the table
    with pytest.raises(PlanError):
        main.check_plans(main.make_planner(), low)
    rig = Rig(main, data_dir, settings={"view_pose_deg": low, "rehearse": True})
    with pytest.raises(RuntimeError, match="view pose is refused"):
        rig.setup()
    assert rig.arm.targets == []


def test_a_view_pose_whose_nod_leaves_the_envelope_is_refused(main: ModuleType) -> None:
    edge = list(main.VIEW_DEG)
    edge[3] = ENVELOPE_DEG["wrist_flex"][1] - 5.0     # the nod's +17 degrees would go past the envelope
    with pytest.raises(PlanError):
        main.check_plans(main.make_planner(), edge)


def test_a_start_pose_the_rise_cannot_leave_safely_is_refused(main: ModuleType, data_dir) -> None:
    # Reaching forward and low: the straight line up to the view pose passes too close to the table.
    low = (0.0, 60.0, 30.0, 60.0, 0.0)
    rig = Rig(main, data_dir, settings={"rehearse": True}, start_deg=low)
    with pytest.raises(RuntimeError, match="Fold it to its rest pose"):
        rig.setup()
    assert rig.arm.targets == []
