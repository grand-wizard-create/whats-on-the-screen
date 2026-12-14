"""The app on a fake SO-101 with a drawn wrist camera and the SDK's real model client, talking to the SDK's
stand-in OpenRouter on 127.0.0.1. No network, no real key, no camera, no arm."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from conftest import FakeCamera, Rig, assert_motion_ok, screen_picture

pytest.importorskip("monorobot.sdk.testing.openrouter")

from monorobot.sdk.testing.openrouter import Reply, StandIn  # noqa: E402

CHAT = "/api/v1/chat/completions"
SONNET = "anthropic/claude-sonnet-5.5"
HAIKU = "anthropic/claude-haiku-5.5"


@pytest.fixture
def standin(fake_key: str) -> Any:
    with StandIn(key=fake_key) as server:
        yield server


@pytest.fixture(autouse=True)
def _logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)


def rig_for(main: ModuleType, data_dir: Path, standin: StandIn, **kw: Any) -> Rig:
    return Rig(main, data_dir, models_url=standin.url, **kw)


def answer_with(standin: StandIn, *replies: Reply) -> None:
    """The stand-in answers the next chat calls with ``replies``, in order (other calls get its defaults)."""
    waiting = deque(replies)
    standin.policy = lambda call: waiting.popleft() if call.path == CHAT and waiting else None


def wait_for_call(standin: StandIn, n: int = 1) -> None:
    """Wait (real time) until the stand-in has received ``n`` chat calls: the call is in flight, not queued."""
    deadline = time.monotonic() + 5.0
    while len(standin.calls_to(CHAT)) < n and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(standin.calls_to(CHAT)) >= n, "the model call never reached the stand-in"


def chats(standin: StandIn) -> list[Any]:
    return standin.calls_to(CHAT)


def gesture_joints(rig: Rig) -> set[int]:
    """Which joints moved during the gesture targets."""
    moves = [joints for _m, joints, _g, label in rig.arm.targets if label == "gesture"]
    if not moves:
        return set()
    spread = np.ptp(np.array(moves), axis=0)
    return {i for i, v in enumerate(spread) if v > 1.0}


# --------------------------------------------------------------------------- answers


def test_yes_nods_and_saves_the_run(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    answer_with(standin, Reply.content("The screen shows a red circle.\nANSWER: YES", model=SONNET, cost=0.004))
    rig = rig_for(main, data_dir, standin)
    assert rig.ask("Is there a red circle on the screen?") == "yes"
    assert gesture_joints(rig) == {main.JOINTS.index("wrist_flex")}
    assert rig.at_view()
    assert_motion_ok(rig.arm, rig.app.rate_hz)

    call = chats(standin)[-1]
    body = call.body
    assert body["model"] == SONNET
    assert body["messages"][0] == {"role": "system", "content": main.SYSTEM_PROMPT}
    content = body["messages"][1]["content"]
    assert content[0] == {"type": "text", "text": "The question about the screen or page: "
                                                  "Is there a red circle on the screen?"}
    assert [p["type"] for p in content] == ["text", "image_url"]
    assert body["max_tokens"] == main.MAX_TOKENS
    assert "plugins" not in body and "tools" not in body and ":online" not in body["model"]
    assert call.headers["authorization"] == "(blanked)" and call.key_matched is True

    [run] = rig.runs()
    assert (run / "question.txt").read_text() == "Is there a red circle on the screen?\n"
    record = json.loads((run / "answer.json").read_text())
    assert record["answer"] == "YES" and record["sentence"] == "The screen shows a red circle."
    assert record["model"] == SONNET and record["cost_usd"] == pytest.approx(0.004)
    frames = list(run.glob("frame.*"))
    assert len(frames) == 1 and frames[0].stat().st_size > 100
    rig.app.on_shutdown()


def test_no_shakes(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    answer_with(standin, Reply.content("The page shows only words.\nANSWER: NO"))
    rig = rig_for(main, data_dir, standin)
    assert rig.ask("Is there a photo on the page?") == "no"
    assert gesture_joints(rig) == {main.JOINTS.index("shoulder_pan")}
    assert rig.at_view()
    assert_motion_ok(rig.arm, rig.app.rate_hz)
    rig.app.on_shutdown()


@pytest.mark.parametrize("text", ["Too much glare.\nANSWER: UNSURE", "I can't tell.", ""])
def test_no_clear_answer_moves_nothing(main: ModuleType, data_dir: Path, standin: StandIn, text: str) -> None:
    answer_with(standin, Reply.content(text))
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    moved = len(rig.arm.targets)
    assert rig.ask("Is it a cat?") == "unsure"
    assert len(rig.arm.targets) == moved and rig.at_view()
    record = json.loads((rig.runs()[-1] / "answer.json").read_text())
    assert record["answer"] == "UNSURE"
    rig.app.on_shutdown()


def test_the_fallback_model_answers_when_the_first_is_down(main: ModuleType, data_dir: Path,
                                                           standin: StandIn) -> None:
    standin.down.add(SONNET)
    answer_with(standin, Reply(), Reply.content("A dog.\nANSWER: YES", model=HAIKU))
    rig = rig_for(main, data_dir, standin)
    assert rig.ask("Is it a dog?") == "yes"
    assert [c.model for c in chats(standin)] == [SONNET, HAIKU]
    rig.app.on_shutdown()


def test_a_failed_call_moves_nothing_and_says_why(main: ModuleType, data_dir: Path, standin: StandIn,
                                                  caplog: pytest.LogCaptureFixture) -> None:
    standin.down.update({SONNET, HAIKU})
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    moved = len(rig.arm.targets)
    assert rig.ask("Is it a dog?") == "failed"
    assert len(rig.arm.targets) == moved
    assert any(r.getMessage().startswith("No answer:") for r in caplog.records)
    rig.app.on_shutdown()


def test_the_picture_is_taken_after_the_settle_time(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    answer_with(standin, Reply.content("A dog.\nANSWER: NO"))
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    typed = rig.app.tick
    rig.inbox.say("Is it a cat?")
    rig.run(lambda r: r.app.phase == "ask" or r.app.outcomes)
    assert rig.app.asked_tick - typed >= round(2.0 * rig.app.rate_hz)
    assert rig.app.frames.seen_tick >= rig.app.settle_until
    rig.run(lambda r: r.idle())
    rig.app.on_shutdown()


def test_a_question_typed_during_a_gesture_is_asked_after_it(main: ModuleType, data_dir: Path,
                                                             standin: StandIn) -> None:
    answer_with(standin, Reply.content("Yes.\nANSWER: YES"), Reply.content("No.\nANSWER: NO"))
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    rig.inbox.say("First?")
    rig.run(lambda r: r.app.phase == "gesture")
    rig.inbox.say("Second?")
    rig.run(lambda r: len(r.app.outcomes) == 2 and r.idle())
    assert rig.app.outcomes == ["yes", "no"]
    assert len(chats(standin)) == 2
    assert_motion_ok(rig.arm, rig.app.rate_hz)
    rig.app.on_shutdown()


def test_no_picture_is_kept_when_keep_pictures_is_off(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    answer_with(standin, Reply.content("A dog.\nANSWER: YES"))
    rig = rig_for(main, data_dir, standin, settings={"keep_pictures": False})
    assert rig.ask("Is it a dog?") == "yes"
    [run] = rig.runs()
    assert sorted(p.name for p in run.iterdir()) == ["answer.json", "question.txt"]
    rig.app.on_shutdown()


# --------------------------------------------------------------------------- the budget


def test_a_question_that_could_pass_the_run_budget_is_not_asked(main: ModuleType, data_dir: Path,
                                                                 standin: StandIn,
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    answer_with(standin, Reply.content("Yes.\nANSWER: YES", cost=0.045))
    rig = rig_for(main, data_dir, standin, settings={"run_budget_usd": 0.05})
    assert rig.ask("First?") == "yes"
    moved = len(rig.arm.targets)
    assert rig.ask("Second?") == "over budget"
    assert len(chats(standin)) == 1, "the refused question was sent"
    assert len(rig.arm.targets) == moved
    assert any("Not asked: this question could cost up to" in r.getMessage() for r in caplog.records)
    rig.app.on_shutdown()


def test_the_worst_case_fits_the_question_budget(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    rig = rig_for(main, data_dir, standin)
    rig.setup()
    worst = rig.app.worst_cost(main.user_prompt("x" * main.MAX_QUESTION_CHARS))
    assert worst == pytest.approx(0.0073, abs=0.001)
    assert worst < 0.02 <= 0.10
    # The README's figures follow the code: "about $0.007" worst case, and "at least N questions" a run.
    readme = (Path(main.__file__).parent / "README.md").read_text()
    said = re.search(r"worst case,\s+about \$(\d+\.\d+)", readme)
    assert said is not None and float(said.group(1)) == pytest.approx(worst, rel=0.2)
    runs = re.search(r"at least (\d+) questions", readme)
    assert runs is not None and int(runs.group(1)) <= 1.00 / worst < 1.2 * int(runs.group(1))
    rig.app.on_shutdown()


def test_the_sdk_budget_refuses_too(main: ModuleType, data_dir: Path, standin: StandIn,
                                    caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_for(main, data_dir, standin, settings={"run_budget_usd": 0.05})
    rig.setup()
    rig.app.worst_cost = lambda prompt: 0.0          # past the app's own check: the SDK's budget is the backstop
    rig.app.models.budget.reserve(0.049)
    assert rig.ask("Is it a dog?") == "budget"
    assert chats(standin) == []
    assert any("spent its model budget" in r.getMessage() for r in caplog.records)
    rig.app.on_shutdown()


# --------------------------------------------------------------------------- stopping


def test_stop_during_the_model_call_ends_at_once(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    answer_with(standin, Reply.content("Yes.\nANSWER: YES", delay_s=20.0))
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    rig.inbox.say("Is it a dog?")
    for _ in range(400):
        if rig.app.phase == "ask":
            break
        rig.tick()
    assert rig.app.phase == "ask"
    wait_for_call(standin)
    pending = rig.app.pending
    sent = len(rig.arm.targets)
    rig.app.finish()                       # Stop: the SDK's stopping flag turns on
    started = time.monotonic()
    rig.app.loop()
    assert time.monotonic() - started < 0.1, "the loop blocked on the model call"
    assert rig.app.halted and rig.app.pending is None and pending.done()
    for _ in range(30):
        rig.app.loop()
        rig.app.tick += 1
    rig.app.on_shutdown()
    assert len(rig.arm.targets) == sent, "the arm moved after Stop"
    assert rig.runs() == []


def test_typed_stop_drops_the_question_and_the_next_one_works(main: ModuleType, data_dir: Path,
                                                              standin: StandIn) -> None:
    answer_with(standin, Reply.content("Yes.\nANSWER: YES", delay_s=20.0), Reply.content("No.\nANSWER: NO"))
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    moved = len(rig.arm.targets)
    rig.inbox.say("Is it a dog?")
    for _ in range(400):
        if rig.app.phase == "ask":
            break
        rig.tick()
    wait_for_call(standin)
    rig.inbox.say("stop")
    rig.app.loop()
    rig.app.tick += 1
    assert rig.app.outcomes == ["stopped"] and rig.app.pending is None
    assert len(rig.arm.targets) == moved and rig.at_view()
    assert rig.ask("Is it a cat?") == "no"
    rig.app.on_shutdown()


def test_typed_stop_during_a_gesture_glides_back_to_the_view_pose(main: ModuleType, data_dir: Path,
                                                                   standin: StandIn) -> None:
    answer_with(standin, Reply.content("Yes.\nANSWER: YES"))
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    rig.inbox.say("Is it a dog?")
    rig.run(lambda r: r.app.phase == "gesture" and len(r.arm.targets) > 200)
    rig.inbox.say("stop")
    rig.run(lambda r: r.idle())
    assert rig.at_view()
    assert_motion_ok(rig.arm, rig.app.rate_hz)
    rig.app.on_shutdown()


def test_a_refused_command_stops_everything(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    rig = rig_for(main, data_dir, standin)
    rig.setup()
    rig.arm.refuse = True
    for _ in range(5):
        rig.tick()
    assert rig.app.halted and rig.app.motion is None
    assert rig.app._finished, "a refused move left the run alive but doing nothing"
    rig.app.on_shutdown()


def test_an_unreadable_picture_inside_the_call_fails_the_question(main: ModuleType, data_dir: Path,
                                                                  standin: StandIn,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_for(main, data_dir, standin)
    rig.run(lambda r: r.idle())
    moved = len(rig.arm.targets)
    real = rig.app.models.background

    def broken(*args: Any, **kwargs: Any) -> Any:
        kwargs["images"] = [b"not a picture"]            # the SDK reads the picture on its worker
        return real(*args, **kwargs)

    rig.app.models.background = broken
    assert rig.ask("Is it a dog?") == "failed"
    assert len(rig.arm.targets) == moved and chats(standin) == []
    assert any(r.getMessage().startswith("No answer:") for r in caplog.records)
    rig.app.on_shutdown()


# --------------------------------------------------------------------------- start and the camera


def test_needs_the_wrist_camera(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    rig = rig_for(main, data_dir, standin, camera=None)
    with pytest.raises(RuntimeError, match="wrist"):
        rig.setup()
    assert chats(standin) == []


def test_needs_an_so101(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    rig = rig_for(main, data_dir, standin, robot_type="lynxmotion_al5d")
    with pytest.raises(RuntimeError, match="SO-101"):
        rig.setup()


def test_a_rejected_key_ends_the_start(main: ModuleType, data_dir: Path, monkeypatch: pytest.MonkeyPatch,
                                       fake_key: str) -> None:
    with StandIn(key="sk-or-v1-" + "a" * 64) as other:
        rig = Rig(main, data_dir, models_url=other.url)
        with pytest.raises(RuntimeError, match="refused the key"):
            rig.setup()
        assert rig.arm.targets == []


def test_no_key_ends_the_start_and_says_rehearse_needs_none(main: ModuleType, data_dir: Path) -> None:
    rig = Rig(main, data_dir)                             # no OPENROUTER_API_KEY: the slot is optional
    with pytest.raises(RuntimeError, match="needs an OpenRouter key.*rehearse"):
        rig.setup()
    assert rig.arm.targets == []


def test_warns_when_the_picture_does_not_follow_the_arm(main: ModuleType, data_dir: Path, standin: StandIn,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    answer_with(standin, Reply.content("A dog.\nANSWER: NO"))
    rig = rig_for(main, data_dir, standin, camera=FakeCamera(lambda n: screen_picture(n)))
    rig.ask("Is it a dog?")
    assert any("may not be the one on its wrist" in r.getMessage() for r in caplog.records)
    rig.app.on_shutdown()


def test_no_warning_when_the_picture_follows_the_arm(main: ModuleType, data_dir: Path, standin: StandIn,
                                                     caplog: pytest.LogCaptureFixture) -> None:
    answer_with(standin, Reply.content("A dog.\nANSWER: NO"))
    rig = rig_for(main, data_dir, standin)
    rig.ask("Is it a dog?")
    assert not any("may not be the one on its wrist" in r.getMessage() for r in caplog.records)
    rig.app.on_shutdown()


def test_no_fresh_picture_means_no_question(main: ModuleType, data_dir: Path, standin: StandIn) -> None:
    class Frozen(FakeCamera):
        def latest_frame(self) -> tuple[Any, int]:
            return screen_picture(0), 1      # the same numbered frame for ever

    rig = rig_for(main, data_dir, standin, camera=Frozen())
    assert rig.ask("Is it a dog?") == "no picture"
    assert chats(standin) == []
    rig.app.on_shutdown()


def test_logs_never_hold_the_key(main: ModuleType, data_dir: Path, standin: StandIn, fake_key: str,
                                 caplog: pytest.LogCaptureFixture) -> None:
    answer_with(standin, Reply.content("A dog.\nANSWER: YES"))
    rig = rig_for(main, data_dir, standin)
    rig.ask("Is it a dog?")
    rig.app.on_shutdown()
    assert caplog.records
    assert all(fake_key not in r.getMessage() for r in caplog.records)
    assert all(fake_key not in p.read_text() for run in rig.runs() for p in run.glob("*.*") if p.suffix != ".png"
               and p.suffix != ".jpg")


# --------------------------------------------------------------------------- rehearse


def test_rehearse_moves_with_no_picture_and_no_model(main: ModuleType, data_dir: Path) -> None:
    rig = Rig(main, data_dir, settings={"rehearse": True})
    rig.app.make_models = lambda settings: pytest.fail("a rehearsal made a model client")
    assert rig.ask("yes") == "rehearsed"
    assert gesture_joints(rig) == {main.JOINTS.index("wrist_flex")}
    n = len(rig.arm.targets)
    assert rig.ask("no") == "rehearsed"
    moves = np.array([j for _m, j, _g, _l in rig.arm.targets[n:]])
    assert set(np.flatnonzero(np.ptp(moves, axis=0) > 1.0)) == {main.JOINTS.index("shoulder_pan")}
    rig.ask("what is this?")
    assert rig.app.frames is None and rig.runs() == []
    assert_motion_ok(rig.arm, rig.app.rate_hz)
    rig.app.on_shutdown()
