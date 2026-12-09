"""Names read from the FoMo bucket never write outside the destination.

Review 2026-12-09: a listed key such as
``data/<traj>/robosense/../../../x`` was joined to the destination unchecked,
and so were the trajectory names read from sizes.json.
"""

from __future__ import annotations

import pytest

from apairo_huggingface.fomo import fetch as fomo_fetch


@pytest.fixture
def bucket(monkeypatch):
    """A fake bucket: ``keys`` is what the listing returns, every file holds b'x'."""
    state = {"keys": []}
    monkeypatch.setattr(fomo_fetch, "list_keys", lambda prefix: state["keys"])
    monkeypatch.setattr(fomo_fetch, "get", lambda url: b"x")
    return state


def test_a_key_climbing_out_of_the_destination_is_refused(bucket, tmp_path):
    root = tmp_path / "fomo"
    traj = "2024-11-21/red_x"
    bucket["keys"] = [(f"data/{traj}/robosense/../../../../escaped.txt", 1)]
    with pytest.raises(ValueError, match="refused"):
        fomo_fetch.fetch_trajectory(traj, root, workers=1)
    assert not (tmp_path / "escaped.txt").exists()
    assert not any(tmp_path.rglob("escaped.txt"))


@pytest.mark.parametrize("traj", ["../outside", "2024-11-21/../../x", "/abs/x", "a//b", "C:/x", "a/b:c"])
def test_a_trajectory_name_must_stay_inside(bucket, tmp_path, traj):
    with pytest.raises(ValueError, match="refused"):
        fomo_fetch.fetch_trajectory(traj, tmp_path / "fomo", workers=1)


def test_plain_keys_still_download(bucket, tmp_path):
    root = tmp_path / "fomo"
    traj = "2024-11-21/red_x"
    bucket["keys"] = [
        (f"data/{traj}/robosense/000001.bin", 1),
        (f"data/{traj}/calib/basler.json", 1),
        (f"data/{traj}/basler/000001.png", 1),  # not a requested sensor
    ]
    out = fomo_fetch.fetch_trajectory(traj, root, workers=1)
    assert out == root / traj
    assert (out / "robosense" / "000001.bin").read_bytes() == b"x"
    assert (out / "calib" / "basler.json").exists()
    assert not (out / "basler").exists()


def test_listed_keys_are_unescaped(monkeypatch):
    xml = (
        "<ListBucketResult><Contents><Key>data/a&amp;b/x.bin</Key>"
        "<Size>3</Size></Contents></ListBucketResult>"
    )
    monkeypatch.setattr(fomo_fetch, "get", lambda url: xml.encode())
    assert fomo_fetch.list_keys("data/") == [("data/a&b/x.bin", 3)]


def test_a_deployment_folder_linked_to_another_disk_still_downloads(bucket, tmp_path):
    """Review 2026-12-09, relecture: a symlinked deployment folder was refused."""
    big = tmp_path / "bigdisk" / "2024-11-21"
    big.mkdir(parents=True)
    root = tmp_path / "fomo"
    root.mkdir()
    (root / "2024-11-21").symlink_to(big)
    traj = "2024-11-21/red_x"
    bucket["keys"] = [(f"data/{traj}/robosense/000001.bin", 1)]
    fomo_fetch.fetch_trajectory(traj, root, workers=1)
    assert (big / "red_x" / "robosense" / "000001.bin").read_bytes() == b"x"
