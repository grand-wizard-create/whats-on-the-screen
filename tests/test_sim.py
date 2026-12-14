"""The rehearsal on the simulated SO-101 follower, run by the SDK's own ``run()``, with what is typed coming
through the run's input file as Robot App Store writes it. The simulated arm has no camera, so this checks
the motion only: no picture is taken and no model is called."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from conftest import APP_CLASS, APP_DIR, SIM_SPEEDUP

SINGLE_GOAL = "single goal"
CUT_GOAL = "was cut to"


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def type_line(path: Path, seq: int, text: str) -> None:
    with path.open("a") as f:
        f.write(json.dumps({"seq": seq, "at": int(time.time() * 1000), "kind": "text", "text": text}) + "\n")


@pytest.mark.slow
def test_a_rehearsal_on_the_simulated_follower_under_run(main: ModuleType, data_dir: Path, tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("monorobot.hal.adapters.sim_so101")
    from monorobot.sdk.app_config import AppConfig

    caplog.set_level(logging.INFO)
    run_input = data_dir / "run.input.jsonl"
    run_input.write_text("")
    run_input.chmod(0o600)
    monkeypatch.setenv("MONOROBOT_RUN_INPUT", str(run_input))

    config = AppConfig.load(APP_DIR / "robot.yaml")
    config.robot.type = "sim_so101_follower"
    config.robot.isolate = False
    config.robot.kwargs = {"robot_id": "sim-follower-1", "state_dir": str(tmp_path / "sim"),
                           "time_scale": SIM_SPEEDUP}
    config.devices = []
    app = getattr(main, APP_CLASS)(config)
    app.make_models = lambda settings: pytest.fail("the rehearsal made a model client")

    seen: list[list[float]] = []
    done, timed_out = threading.Event(), threading.Event()

    def drive() -> None:
        deadline = time.monotonic() + 120.0
        typed = 0
        while not done.wait(0.02):
            if time.monotonic() > deadline:
                timed_out.set()
                app.finish()
                return
            try:
                ready = app.phase == "ready" and app.motion is None and not app.queue
                outcomes = list(app.outcomes)
            except AttributeError:          # setup() hasn't run yet
                continue
            if ready and typed == len(outcomes):
                if typed == 2:
                    app.finish()
                    return
                typed += 1
                type_line(run_input, typed, "yes" if typed == 1 else "what is this?")
            if app.motion is not None:
                seen.append(list(app.at))

    sim_log = logging.getLogger("monorobot.hal.adapters.sim_so101")
    warnings = _Warnings()
    sim_log.addHandler(warnings)
    driver = threading.Thread(target=drive, daemon=True)
    driver.start()
    try:
        code = app.run()
    finally:
        done.set()
        driver.join(timeout=2.0)
        sim_log.removeHandler(warnings)

    assert not timed_out.is_set(), "the rehearsal took over 120 s"
    assert code == 0, app.error
    assert app.rehearse and app.simulated and app.models is None
    assert app.outcomes == ["rehearsed", "rehearsed"]
    jumps = [m for m in warnings.messages if SINGLE_GOAL in m or CUT_GOAL in m]
    assert not jumps, jumps
    assert app.robot.big_goals == 0 and getattr(app.robot, "cut_goals", 0) == 0
    assert any("Rehearsal (the simulated arm has no wrist camera)" in r.getMessage() for r in caplog.records)
    assert any("a nod then a shake" in r.getMessage() for r in caplog.records)
    assert not (data_dir / "runs").exists()
    moved = np.ptp(np.array(seen), axis=0)
    assert moved[main.JOINTS.index("wrist_flex")] > 30.0 and moved[main.JOINTS.index("shoulder_pan")] > 30.0
    state: dict[str, Any] = json.loads((tmp_path / "sim" / "sim-follower-1.json").read_text())
    assert state
