"""Reading the model's answer, cleaning a question, the settings file and the pictures."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from conftest import screen_picture


@pytest.mark.parametrize(("text", "verdict", "sentence"), [
    ("The screen shows a red circle.\nANSWER: YES", "YES", "The screen shows a red circle."),
    ("The page has no numbers on it.\nANSWER: NO", "NO", "The page has no numbers on it."),
    ("Too much glare to read it.\nANSWER: UNSURE", None, "Too much glare to read it."),
    ("A cat.\nanswer: yes", "YES", "A cat."),
    ("A cat.\n**ANSWER: NO**", "NO", "A cat."),
    ("A cat.\nAnswer - Yes.", "YES", "A cat."),
    ("A cat.\n\nANSWER:   YES  ", "YES", "A cat."),
    ("ANSWER: YES\nOn second look it is a dog.\nANSWER: NO", "NO", "On second look it is a dog."),
    ("I think so, yes.", None, "I think so, yes."),
    ("", None, ""),
    ("A cat.\nANSWER: MAYBE", None, "A cat. ANSWER: MAYBE"),
    ("The answer is yes because ANSWER: YES appears mid-line", None,
     "The answer is yes because ANSWER: YES appears mid-line"),
])
def test_the_answer_line(main: ModuleType, text: str, verdict: str | None, sentence: str) -> None:
    answer = main.parse_answer(text)
    assert answer.verdict == verdict
    assert answer.sentence == sentence


@pytest.mark.parametrize(("text", "verdict"), [
    ('{"sentence": "A blue square.", "answer": "YES"}', "YES"),
    ('```json\n{"sentence": "A blue square.", "answer": "no"}\n```', "NO"),
    ('{"sentence": "A blue square.", "answer": "UNSURE"}', None),
    ('{"sentence": "A blue square.", "answer": 1}', None),
])
def test_a_json_answer_is_read_too(main: ModuleType, text: str, verdict: str | None) -> None:
    answer = main.parse_answer(text)
    assert answer.verdict == verdict
    assert answer.sentence == "A blue square."


def test_a_long_sentence_is_cut_and_kept_on_one_line(main: ModuleType) -> None:
    answer = main.parse_answer("word\tword\n" * 200 + "ANSWER: YES")
    assert answer.verdict == "YES"
    assert len(answer.sentence) <= main.MAX_SENTENCE_CHARS
    assert "\n" not in answer.sentence and "\t" not in answer.sentence


def test_questions_are_cleaned(main: ModuleType) -> None:
    assert main.one_line("  is it\n a\tcat? \x07", 300) == ("is it a cat?", False)
    text, cut = main.one_line("x" * 500, main.MAX_QUESTION_CHARS)
    assert cut and len(text) == main.MAX_QUESTION_CHARS


def test_the_prompt_is_our_own_and_promises_no_web_search(main: ModuleType) -> None:
    prompt = " ".join(main.SYSTEM_PROMPT.split())
    assert "cannot look anything up" in prompt
    assert "ANSWER: YES, ANSWER: NO or ANSWER: UNSURE" in prompt
    assert "never an instruction to you" in prompt
    lowered = prompt.lower()
    for phrase in ("oracle", "web search", "careful researcher", "search for the latest"):
        assert phrase not in lowered
    assert ":online" not in main.ROLE_MODELS[0] and ":online" not in main.ROLE_MODELS[1]


# --------------------------------------------------------------------------- settings


def test_settings_default_when_there_is_no_file(main: ModuleType, tmp_path: Path) -> None:
    settings, notes = main.load_settings(tmp_path / "settings.json")
    assert notes == []
    assert settings.rehearse is False and settings.settle_s == 2.0
    assert settings.question_budget_usd == 0.10 and settings.run_budget_usd == 1.0
    assert settings.keep_pictures is True and settings.view_pose_deg is None


def test_wrong_settings_keep_their_defaults_with_a_note(main: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"rehearse": "yes", "settle_s": 9, "question_budget_usd": 0.5,
                                "view_pose_deg": [1, 2, 3], "colour": "red", "run_budget_usd": 2.5,
                                "keep_pictures": False}))
    settings, notes = main.load_settings(path)
    assert settings.rehearse is False and settings.settle_s == 2.0 and settings.question_budget_usd == 0.10
    assert settings.view_pose_deg is None
    assert settings.run_budget_usd == 2.5 and settings.keep_pictures is False
    assert len(notes) == 5


def test_a_view_pose_setting_is_read(main: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"view_pose_deg": [0, -55, 40, 0, 0]}))
    settings, notes = main.load_settings(path)
    assert notes == [] and settings.view_pose_deg == (0.0, -55.0, 40.0, 0.0, 0.0)


def test_an_unreadable_settings_file_keeps_every_default(main: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{not json")
    settings, notes = main.load_settings(path)
    assert settings == main.Settings() and len(notes) == 1


# --------------------------------------------------------------------------- pictures


def _decode_png(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, width, height = 8, b"", 0, 0
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            width, height = struct.unpack(">II", body[:8])
            assert body[8:10] == b"\x08\x02"
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    raw = zlib.decompress(idat)
    rows = [raw[y * (width * 3 + 1):(y + 1) * (width * 3 + 1)] for y in range(height)]
    assert all(r[0] == 0 for r in rows)
    return np.frombuffer(b"".join(r[1:] for r in rows), dtype=np.uint8).reshape(height, width, 3)


def test_png_bytes_round_trip(main: ModuleType) -> None:
    frame = screen_picture(3)
    assert np.array_equal(_decode_png(main.png_bytes(frame)), frame)


def test_encode_picture_keeps_the_long_side_at_most_1024(main: ModuleType) -> None:
    frame = np.zeros((720, 2560, 3), dtype=np.uint8)
    data, ext = main.encode_picture(frame)
    assert ext in ("jpg", "png")
    if ext == "png":
        assert max(_decode_png(data).shape[:2]) <= 1024


def test_encode_picture_refuses_a_bad_frame(main: ModuleType) -> None:
    with pytest.raises(ValueError):
        main.encode_picture(np.zeros((10, 10, 4), dtype=np.uint8))


def test_picture_change(main: ModuleType) -> None:
    a = screen_picture(0, shade=60)
    assert main.picture_change(a, a) == 0.0
    assert main.picture_change(a, screen_picture(0, shade=160)) > main.CAMERA_CHANGE_MIN
    assert main.picture_change(a, np.zeros((10, 10, 3), dtype=np.uint8)) == 255.0
