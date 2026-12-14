"""``monorobot build`` packages the app, and the listing says only what is true."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from conftest import APP_DIR, built_manifest

THIRD_PARTY = ("RUA", "Hebbian", "Unitree", "RobotSkills", "Navi", "Roomba")


def _pyproject() -> dict:
    return tomllib.loads((APP_DIR / "pyproject.toml").read_text())


def _has(text: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE) is not None


def test_the_listing_names_no_third_party(main) -> None:
    project = _pyproject()
    tool = project["tool"]["monorobot"]
    for text in (project["project"]["name"], project["project"]["description"], tool["description"],
                 main.APP_TITLE, APP_DIR.name):
        assert not any(_has(text, name) for name in THIRD_PARTY), text
    readme = (APP_DIR / "README.md").read_text()
    title, _, rest = readme.partition("\n## ")
    assert not any(_has(title, name) for name in THIRD_PARTY), "the README's title or opening names a third party"
    credits = readme.split("## Credits", 1)[1]
    assert "Not affiliated with or endorsed by Hebbian Robotics." in credits
    outside_credits = readme.split("## Credits", 1)[0]
    assert not any(_has(outside_credits, name) for name in THIRD_PARTY)


def test_the_listing_claims_no_web_search_and_no_real_robot_run() -> None:
    project = _pyproject()
    description = project["tool"]["monorobot"]["description"]
    readme = (APP_DIR / "README.md").read_text()
    for text in (description, readme):
        lowered = text.lower()
        assert "checks the web" not in lowered and "searches the web" not in lowered
        assert "no web search" in lowered
        assert "not yet run on a real arm" in lowered
    assert "simulat" in description.lower() and "stand-in" in description.lower()


def test_the_notice_and_the_mit_text_ship() -> None:
    notice = (APP_DIR / "NOTICE").read_text()
    assert "Apache License, Version 2.0" in notice
    assert ("Portions adapted from Hebbian Robotics RUA (MIT), Copyright (c) 2026 Hebbian Robotics; "
            "see licenses/hebbian-rua-MIT.txt") in notice
    mit = (APP_DIR / "licenses" / "hebbian-rua-MIT.txt").read_text()
    assert mit.startswith("MIT License") and "Copyright (c) 2026 Hebbian Robotics" in mit
    assert mit.strip() in notice, "the built package ships NOTICE, not licenses/: the MIT text must be in NOTICE"
    assert "Apache License" in (APP_DIR / "LICENSE").read_text()


@pytest.mark.slow
def test_monorobot_build_packages_it(tmp_path: Path) -> None:
    manifest, names, _package = built_manifest(tmp_path)
    assert manifest["name"] == "whats-on-the-screen" and manifest["version"] == "0.1.0"
    assert manifest["compat"]["robots"] == ["hf_so101_follower"]
    assert manifest["permissions"]["network"] is True
    assert manifest["whats_new"] == "First version."
    assert [slot["name"] for slot in manifest["api_keys"]] == ["model"]
    assert manifest["api_keys"][0]["providers"] == ["openrouter"]
    assert manifest["api_keys"][0]["required"] is False, "Robot App Store would ask for a key to rehearse"
    assert manifest["license"] == "Apache-2.0"
    for member in ("main.py", "robot.yaml", "pyproject.toml", "README.md", "LICENSE", "NOTICE"):
        assert any(n == member or n.endswith("/" + member) for n in names), member
    assert not any("/tests/" in f"/{n}" for n in names), "the tests were packaged"
