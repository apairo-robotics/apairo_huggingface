"""What a fresh install gets from ``pyproject.toml``."""

from __future__ import annotations

import tomllib
from pathlib import Path


def test_lerobot_is_required_with_its_dataset_extra():
    """From lerobot 0.6, ``lerobot.datasets`` needs ``lerobot[dataset]``: without it
    every export fails on import."""
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = [r for r in project["project"]["dependencies"] if r.startswith("lerobot")]
    assert len(requirements) == 1 and requirements[0].startswith("lerobot[dataset]"), requirements
