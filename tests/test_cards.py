"""The dataset cards against the code they document."""

from __future__ import annotations

from pathlib import Path

from apairo_huggingface.fomo import config, export

HUB = Path(__file__).parents[1] / "hub"


def test_fomo_card_names_what_the_export_writes_today():
    """The card tables the withdrawn export (``images.front``, last 10 m dropped)
    but gives ``apairo-fomo export`` to reproduce it, which writes something else."""
    card = (HUB / "fomo_dataset_card.md").read_text(encoding="utf-8")
    assert f"`{export.image_key(config.EXPORT_CAMERA)}`" in card
    assert "first 10 m" in card
