"""FoMo end to end on a synthetic trajectory: label_scans -> label_images ->
frames -> to_lerobot -> reload. Image ``k`` has intensity ``6 k``, the robot
accelerates along the lidar -x and the command's linear part is its own stamp,
so each exported row can be checked against the instant it claims to be."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from apairo import ChannelWriter
from apairo_huggingface.fomo import config, export
from apairo_huggingface.fomo.format import RECORD
from apairo_huggingface.fomo.labeling import label_images, label_scans

T0 = 1732203312_000000      # us
N_SCANS = 24
CAM_OFFSET_US = 37_000      # the camera ticks 37 ms after each scan
MIN_FUTURE_PATH = 4.0       # m; the synthetic drive is ~10 m long
# The real rig (calib/transforms.json of a 2024-11-21 trajectory).
TRANSFORMS = [
    {"from": "base_link", "to": "robosense", "position": {"x": 0.0, "y": 0.0, "z": 0.0},
     "orientation": {"x": 0.0, "y": 0.0, "z": 1.0, "w": 0.0}},
    {"from": "robosense", "to": "basler",
     "position": {"x": 1.066401777414892, "y": -0.04479714911878229, "z": -0.2229260982579288},
     "orientation": {"x": 0.5643909887493772, "y": -0.5554999657574516, "z": 0.42771568621203176, "w": -0.43582323438538856}},
    {"from": "robosense", "to": "zedx_left",
     "position": {"x": -0.07952352627148711, "y": -0.04440832511705086, "z": -0.21333361167112735},
     "orientation": {"x": 0.5729177995838587, "y": 0.5754445229626066, "z": -0.4169693162625371, "w": -0.4083691775928738}},
    {"from": "zedx_left", "to": "zedx_right", "position": {"x": 0.119702, "y": -0.000191556, "z": 5.27709e-05},
     "orientation": {"x": 0.0013524997200016092, "y": 0.004252502083427449, "z": 0.0005769131339936735, "w": 0.9999898770196494}},
]


def distance(t):
    """Metres driven ``t`` seconds after T0: accelerating."""
    return 2.0 * t * t


def _trajectory(traj, camera=config.CAMERA):
    """A FoMo trajectory directory; returns the camera stamps (us)."""
    for name in ("robosense", "calib", "metadata", camera):
        (traj / name).mkdir(parents=True)
    (traj / "calib" / "transforms.json").write_text(json.dumps(TRANSFORMS))
    # Ground 1.114 m below the lidar, ahead of the robot (its -x).
    gx, gy = np.meshgrid(np.arange(-30.0, -2.0, 0.25), np.arange(-6, 6, 0.25))
    rec = np.zeros(gx.size, dtype=RECORD)
    rec["x"], rec["y"], rec["z"] = gx.ravel(), gy.ravel(), -1.114
    scan_us = [T0 + 100_000 * k for k in range(N_SCANS)]
    for us in scan_us:
        rec["t"] = us + np.arange(len(rec)) % 1000
        rec.tofile(traj / "robosense" / f"{us}.bin")
    with ChannelWriter(traj, config.POSES, loader="npys", timestamps_from="robosense", sources=["robosense"]) as w:
        for k, us in enumerate(scan_us):
            T = np.eye(4)
            T[0, 3] = -distance((us - T0) * 1e-6)              # forward = lidar -x
            w.add(T, stem=f"{k:06d}", timestamp=us * 1e-6)
    cam_us = [us + CAM_OFFSET_US for us in scan_us]
    for k, us in enumerate(cam_us):
        rgba = np.full((1200, 1920, 4), 255, np.uint8)   # the real ZED X resolution, RGBA like its PNGs
        rgba[..., :3] = 6 * k
        Image.fromarray(rgba).save(traj / camera / f"{us}.png", compress_level=1)
    # ~50 Hz commands, linear part = seconds since T0 (so "previous" is checkable).
    t = np.arange(T0 - 500_000, scan_us[-1] + 500_000, 20_000)
    lines = ["timestamp,lx,az\n"] + [f"{us},{(us - T0) * 1e-6:.6f},{0.001 * i:.6f}\n" for i, us in enumerate(t)]
    (traj / "metadata" / "cmd_velocity.csv").write_text("".join(lines))
    return cam_us


@pytest.fixture(scope="module")
def labelled(tmp_path_factory):
    traj = tmp_path_factory.mktemp("fomo_e2e") / "2024-11-21" / "red_synth"
    cam_us = _trajectory(traj)
    label_scans(traj)
    written = label_images(traj)
    return traj, cam_us, written


def test_every_row_is_the_instant_of_its_image(labelled, monkeypatch):
    monkeypatch.setattr(export, "MIN_FUTURE_PATH", MIN_FUTURE_PATH)
    traj, cam_us, written = labelled
    assert written == N_SCANS - 1          # the last image is after the last pose: no pose to interpolate
    rows = list(export.frames(traj, camera=config.CAMERA))
    t_cam = (np.asarray(cam_us[:written]) - T0) * 1e-6
    ahead = distance((N_SCANS - 1) * 0.1) - distance(t_cam)   # path left after each image
    assert len(rows) == int((ahead >= MIN_FUTURE_PATH).sum()) > 5
    for r, f in enumerate(rows):
        k = int(round(np.median(f["observation.images.front"]) / 6))
        assert k == r
        # base_link (+x forward), relative to the first exported frame, interpolated at the image.
        np.testing.assert_allclose(f["observation.state"][:3], [distance(t_cam[k]) - distance(t_cam[0]), 0, 0],
                                   atol=0.05)
        np.testing.assert_allclose(f["observation.state"][3:], [0, 0, 0, 1], atol=1e-6)
        # The command in force: the last one at or before the image (50 Hz).
        assert -0.0201 <= f["action"][0] - t_cam[k] <= 1e-4
    assert {0, 1} <= set(np.unique(rows[0]["observation.traversability_mask"]).tolist())


def test_lerobot_round_trip(labelled, monkeypatch, tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    monkeypatch.setattr(export, "MIN_FUTURE_PATH", MIN_FUTURE_PATH)
    traj, _, _ = labelled
    expected = list(export.frames(traj, camera=config.CAMERA))
    export.to_lerobot([traj], "test/fomo", camera=config.CAMERA, root=tmp_path / "lr")
    data = LeRobotDataset("test/fomo", root=tmp_path / "lr")
    assert data.num_episodes == 1 and data.num_frames == len(expected)
    for i in (0, len(expected) - 1):
        np.testing.assert_allclose(data[i]["observation.state"].numpy(), expected[i]["observation.state"])
        np.testing.assert_allclose(data[i]["action"].numpy(), expected[i]["action"])
    assert data[0]["observation.images.front"].shape == (3, 600, 960)


@pytest.mark.parametrize("camera", ["zedx_right", "basler"])
def test_export_follows_the_camera_footprint_and_name(camera, tmp_path, monkeypatch):
    """Review 2026-12-09: ``export --camera basler`` filtered on the path ahead although its
    mask carries the past footprint, and named the rear image ``images.front``;
    zedx_right was missing from the packaged declaration (KeyError)."""
    from apairo_huggingface.fomo.calibration import FOOTPRINT

    monkeypatch.setattr(export, "MIN_FUTURE_PATH", MIN_FUTURE_PATH)
    traj = tmp_path / "2024-11-21" / "red_synth"
    cam_us = _trajectory(traj, camera=camera)
    label_scans(traj)
    label_scans(traj, footprint="past")
    n = label_images(traj, camera=camera)
    rows = list(export.frames(traj, camera=camera))
    key = "observation.images." + ("rear" if FOOTPRINT[camera] == "past" else "front")
    assert key in rows[0]
    assert key in export.features(600, 960, camera)
    assert rows
    t_cam = (np.asarray(cam_us[:n]) - T0) * 1e-6
    path = distance(t_cam)                                  # driven so far, at each image
    total = distance((N_SCANS - 1) * 0.1)
    keep = path >= MIN_FUTURE_PATH if FOOTPRINT[camera] == "past" else total - path >= MIN_FUTURE_PATH
    assert len(rows) == int(keep.sum())
    if FOOTPRINT[camera] == "past":
        assert all((r["observation.traversability_mask"] == 1).any() for r in rows)


def test_export_defaults_to_the_basler_and_refuses_an_irregular_camera(tmp_path, monkeypatch):
    """HF-12: the LeRobot export takes the Basler (regular 100 ms) by default; a camera
    whose measured cadence is not regular at FPS is refused, like sim_amiad.export_fps."""
    import inspect

    from apairo_huggingface.fomo import cli

    assert config.EXPORT_CAMERA == "basler"
    for fn in (export.frames, export.aligned, export.features, export.to_lerobot):
        assert inspect.signature(fn).parameters["camera"].default == "basler"
    assert export.FPS == 10
    seen = {}
    real_to_lerobot = export.to_lerobot
    monkeypatch.setattr(export, "to_lerobot", lambda trajs, repo_id, **kw: seen.update(kw))
    monkeypatch.setattr(export, "image_quality",
                        lambda t, camera=None: {"mean_intensity": 0.0, "saturated_share": 0.0})
    (tmp_path / "t" / config.TRAV_MASKS["basler"]).mkdir(parents=True)
    cli.main(["export", str(tmp_path / "t")])
    assert seen["camera"] == "basler"

    stamps = 1_000.0 + 0.1 * np.arange(20)
    assert export.export_fps(stamps) == 10
    jittery = stamps.copy()
    jittery[10:] += 0.04                                   # one 140 ms interval: a dropped tick
    with pytest.raises(ValueError, match="irregular camera cadence"):
        export.export_fps(jittery)

    traj = tmp_path / "2024-11-21" / "red_synth"
    for camera, ts in (("basler", stamps), ("zedx_left", jittery)):
        mask = traj / config.TRAV_MASKS[camera]
        mask.mkdir(parents=True)
        np.savetxt(mask / "timestamps.txt", ts)
    assert export.check_cadence(traj) == 10
    with pytest.raises(ValueError, match="zedx_left: irregular camera cadence"):
        real_to_lerobot([traj], "test/fomo", camera="zedx_left", root=tmp_path / "lr")


def _episode_rows(root, repo_id):
    """``{episode: [(image index k, LeRobot timestamp, state), ...]}`` of a written export."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset(repo_id, root=root)
    episodes = {}
    for i in range(data.num_frames):
        row = data[i]
        k = int(round(float(row["observation.images.front"].median()) * 255 / 6))
        episodes.setdefault(int(row["episode_index"]), []).append(
            (k, float(row["timestamp"]), row["observation.state"].numpy()))
    return episodes


def _check_gapless(episodes):
    """Every LeRobot timestamp is its image's own instant, and each episode starts at the identity."""
    for rows in episodes.values():
        k0 = rows[0][0]
        np.testing.assert_allclose(rows[0][2], [0, 0, 0, 0, 0, 0, 1], atol=1e-6)
        for k, stamp, _ in rows:
            assert stamp == pytest.approx((k - k0) * 0.1, abs=1e-3)


def test_a_frame_without_command_cuts_the_episode(tmp_path, monkeypatch):
    """A hole in the command log drops camera frames after the cadence check: the
    later ones were stamped as if nothing was missing."""
    pytest.importorskip("lerobot")
    monkeypatch.setattr(export, "MIN_FUTURE_PATH", 0.0)
    traj = tmp_path / "2024-11-21" / "red_synth"
    _trajectory(traj)
    log = traj / "metadata" / "cmd_velocity.csv"
    header, *lines = log.read_text().splitlines(True)
    log.write_text("".join([header] + [
        line for line in lines if not T0 + 800_000 <= int(line.split(",")[0]) < T0 + 1_600_000]))
    label_scans(traj)
    label_images(traj)
    export.to_lerobot([traj], "test/fomo", camera=config.CAMERA, root=tmp_path / "lr")
    episodes = _episode_rows(tmp_path / "lr", "test/fomo")
    _check_gapless(episodes)
    ks = [[k for k, _, _ in rows] for rows in episodes.values()]
    assert ks == [list(range(0, 9)), list(range(16, N_SCANS - 1))]
    index = json.loads((tmp_path / "lr" / "meta" / "apairo_recordings.json").read_text())
    assert index == [{"recording": "2024-11-21/red_synth", "episodes": [0, 1]}]


def test_a_frame_without_mask_cuts_the_episode(tmp_path, monkeypatch):
    """One camera frame without a scan (hence without a mask) refused the whole
    export, every trajectory of it."""
    pytest.importorskip("lerobot")
    monkeypatch.setattr(export, "MIN_FUTURE_PATH", 0.0)
    trajs = [tmp_path / "2024-11-21" / name for name in ("red_ok", "red_gap")]
    for traj in trajs:
        _trajectory(traj)
        label_scans(traj)
        label_images(traj)
    mask = trajs[1] / config.TRAV_MASKS[config.CAMERA]
    stamps = (mask / "timestamps.txt").read_text().splitlines(True)
    sorted(mask.glob("*.png"))[10].unlink()
    (mask / "timestamps.txt").write_text("".join(stamps[:10] + stamps[11:]))
    export.to_lerobot(trajs, "test/fomo", camera=config.CAMERA, root=tmp_path / "lr")
    episodes = _episode_rows(tmp_path / "lr", "test/fomo")
    _check_gapless(episodes)
    ks = [[k for k, _, _ in rows] for rows in episodes.values()]
    assert ks == [list(range(N_SCANS - 1)), list(range(0, 10)), list(range(11, N_SCANS - 1))]
    index = json.loads((tmp_path / "lr" / "meta" / "apairo_recordings.json").read_text())
    assert [r["episodes"] for r in index] == [[0], [1, 2]]


def test_dropped_frames_are_a_cadence_but_another_rate_is_not():
    stamps = 1_000.0 + 0.1 * np.arange(20)
    assert export.export_fps(np.delete(stamps, [5, 11, 12])) == 10
    with pytest.raises(ValueError, match="irregular camera cadence"):
        export.export_fps(1_000.0 + 0.2 * np.arange(20))        # a 5 fps camera
    with pytest.raises(ValueError, match="irregular camera cadence"):
        export.export_fps(np.sort(np.append(stamps, stamps[3])))  # a repeated stamp


def test_a_trajectory_too_short_for_a_frame_is_skipped(tmp_path, monkeypatch, caplog):
    """A trajectory shorter than MIN_FUTURE_PATH raised a bare StopIteration."""
    pytest.importorskip("lerobot")
    monkeypatch.setattr(export, "MIN_FUTURE_PATH", MIN_FUTURE_PATH)
    long = tmp_path / "2024-11-21" / "red_long"
    _trajectory(long)
    short = [tmp_path / "2024-11-21" / name for name in ("red_short", "red_short_too")]
    with monkeypatch.context() as patched:
        patched.setitem(globals(), "N_SCANS", 10)                 # 1.6 m of path
        for traj in short:
            _trajectory(traj)
    for traj in (long, *short):
        label_scans(traj)
        label_images(traj)
    data = export.to_lerobot([short[0], long, short[1]], "test/fomo", camera=config.CAMERA,
                             root=tmp_path / "lr")
    assert data.meta.total_episodes == 1
    assert "red_short" in caplog.text and "red_short_too" in caplog.text
    with pytest.raises(ValueError, match="no trajectory has a frame"):
        export.to_lerobot(short, "test/fomo", camera=config.CAMERA, root=tmp_path / "lr2")
