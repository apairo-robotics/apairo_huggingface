"""End-to-end tests for the TartanDrive -> LeRobot export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apairo_huggingface import aligned_frames, config, episodes, load_tartan, to_lerobot, validate


def test_validate_matches_schema(tartan_root, n_episodes, n_frames):
    """The apairo read path yields frames matching the declared feature schema."""
    features, counts = validate(load_tartan(tartan_root))

    assert len(counts) == n_episodes
    assert sum(counts) == n_frames
    assert features["observation.state"]["shape"] == (config.POSE_DIM,)
    assert features["action"]["shape"] == (len(config.ACTION_NAMES),)
    assert features["observation.images.front"]["dtype"] == "video"


def test_to_lerobot_roundtrip(tartan_root, tmp_path, n_episodes, n_frames):
    """Exporting produces a valid LeRobotDataset that reloads with the expected
    features and shapes."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = tmp_path / "dataset"
    repo_id = "apairo-demo/tartandrive_offroad"

    written = to_lerobot(load_tartan(tartan_root), repo_id, push=False, root=out)
    assert written.num_episodes == n_episodes
    assert written.num_frames == n_frames

    reloaded = LeRobotDataset(repo_id, root=out)
    assert reloaded.num_episodes == n_episodes
    assert reloaded.fps == config.FPS

    frame = reloaded[0]
    assert frame["observation.state"].shape == (config.POSE_DIM,)
    assert frame["action"].shape == (len(config.ACTION_NAMES),)
    assert frame["task"] == config.TASK
    assert frame["observation.images.front"].ndim == 3   # (C, H, W)


def _utm_odometry(seq, step=0.26, yaw=np.radians(30.0)):
    """Overwrite a recording's gps_odom with UTM-scale rows (x ~ 4.48e6 m, where
    float32 spacing is 0.5 m) driving ``step`` metres per frame along ``yaw``."""
    path = Path(seq) / config.STATE / "odometry.npy"
    rows = np.load(path)
    times = np.loadtxt(Path(seq) / config.STATE / "timestamps.txt")
    k = (times - times[0]) / (times[1] - times[0]) / 5   # frames since the first row (50 Hz rows, 10 Hz frames)
    rows[:, 0] = 4_479_748.098 + step * k * np.cos(yaw)
    rows[:, 1] = -603_117.905 + step * k * np.sin(yaw)
    rows[:, 2] = 300.516
    rows[:, 3:7] = [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]
    np.save(path, rows)


def test_state_is_relative_to_the_episode_start_and_not_quantised(tartan_root):
    """UTM-scale positions cast straight to float32 fall on a 0.5 m grid; the
    exported state is the pose relative to the episode's first frame, in its
    vehicle frame, subtracted in float64 before the cast."""
    for seq in sorted(Path(tartan_root).iterdir()):
        if seq.is_dir():
            _utm_odometry(seq)
    for recording in episodes(load_tartan(tartan_root)):
        states = np.stack([np.asarray(s.data[config.STATE]) for s in aligned_frames(recording)])
        assert states.dtype == np.float32
        np.testing.assert_allclose(states[0], [0, 0, 0, 0, 0, 0, 1], atol=1e-7)
        # 0.26 m straight ahead per frame, the heading folded into the first frame.
        expected = np.column_stack([0.26 * np.arange(len(states)), np.zeros((len(states), 5)),
                                    np.ones(len(states))])
        np.testing.assert_allclose(states, expected, atol=1e-4)


def test_dataset_card_states_the_code_s_tolerance_and_state():
    """The published card shows the export's own synchronization and state op."""
    card = (Path(__file__).parents[1] / "hub" / "dataset_card.md").read_text(encoding="utf-8")
    assert f"tolerance={config.TOLERANCE})" in card
    assert f"±{config.TOLERANCE * 1000:.0f} ms" in card
    assert "RelativeTo(origin)" in card


def test_export_keeps_the_recording_names_and_the_source_time(tartan_root, tmp_path):
    """Review 2026-12-09: the export kept neither the recording of an episode nor
    the source time of a frame, so no join with the eval benchmark was possible."""
    import json

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    tartan = load_tartan(tartan_root)
    written = to_lerobot(tartan, "apairo-demo/tartandrive_offroad", push=False, root=tmp_path / "dataset")

    recordings = json.loads((Path(written.root) / "meta" / "apairo_recordings.json").read_text())
    names = [r.name for r in episodes(tartan)]
    assert [r["recording"] for r in recordings] == names
    assert sum((r["episodes"] for r in recordings), []) == list(range(len(names)))

    reloaded = LeRobotDataset("apairo-demo/tartandrive_offroad", root=tmp_path / "dataset")
    got = reloaded.hf_dataset.with_format(None)["observation.source_time"]  # float64 on disk
    expected = [s.timestamp - rec["source_time_origin"]
                for rec, r in zip(recordings, episodes(tartan)) for s in aligned_frames(r)]
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_source_time_survives_the_lerobot_read(tartan_root, tmp_path):
    """Review 2026-12-09, relecture: LeRobotDataset reads float32, so the source time
    must tell two frames 0.1 s apart (and add back to the epoch stamp)."""
    import json

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    tartan = load_tartan(tartan_root)
    written = to_lerobot(tartan, "apairo-demo/srct", push=False, root=tmp_path / "dataset")
    recordings = json.loads((Path(written.root) / "meta" / "apairo_recordings.json").read_text())
    ds = LeRobotDataset("apairo-demo/srct", root=tmp_path / "dataset")
    t = [float(ds[i]["observation.source_time"].reshape(-1)[0]) for i in range(3)]
    assert np.diff(t) == pytest.approx(0.1, abs=1e-3)
    first = next(aligned_frames(r)[0].timestamp for r in episodes(tartan))
    assert t[0] + recordings[0]["source_time_origin"] == pytest.approx(first, abs=1e-3)


def _shift_camera_clock(seq, seconds=5.0):
    path = Path(seq) / config.CAMERA / "timestamps.txt"
    stamps = np.loadtxt(path) + seconds
    path.write_text("".join(f"{x:.6f}\n" for x in stamps))


def test_empty_recording_is_skipped_by_validate_and_export(tartan_root, tmp_path, capsys):
    """Review 2026-12-09: the dry-run accepted a recording with no aligned frame
    that the export then refused half-way; both now skip it, and say so."""
    root = Path(tartan_root)
    _shift_camera_clock(root / "forest_00")          # the first one: it used to give an IndexError

    _, counts = validate(load_tartan(tartan_root))
    assert counts[0] == 0 and counts[1] > 0
    assert "forest_00" in capsys.readouterr().out

    written = to_lerobot(load_tartan(tartan_root), "apairo-demo/skip", push=False, root=tmp_path / "ds")
    assert written.num_episodes == 1 and written.num_frames == counts[1]


def test_load_tartan_fallback_skips_a_recording_without_cmd(tartan_root, capsys):
    """Review 2026-12-09: the fallback probed with ``cmd`` and raised KeyError on a
    recording extracted without it, instead of skipping that recording."""
    import shutil

    root = Path(tartan_root)
    shutil.rmtree(root / "forest_01" / "cmd")
    loaded = load_tartan(tartan_root)
    assert len(loaded) == 1
    assert "forest_01" in capsys.readouterr().out


NO_FIX = [0.0, -166021.4430805405, 0.0, 0.0, -0.0, 0.0, 1.0]   # UTM of latitude 0, longitude 0


def _lose_ins_fix(seq, first, last):
    """The INS writes the null solution on the frames ``first..last`` (50 Hz rows,
    the first frame at row 5), as recorded in the published dataset."""
    path = Path(seq) / config.STATE / "odometry.npy"
    rows = np.load(path)
    rows[5 * first + 3:5 * last + 8, :config.POSE_DIM] = NO_FIX
    np.save(path, rows)


@pytest.mark.parametrize("lost", [(4, 5), (0, 1)], ids=["last frames", "first frames"])
def test_frames_without_an_ins_solution_are_left_out(tartan_root, lost, capsys):
    """2026-12-23, published tartandrive_offroad, episode 18, frames 61 and 62: the INS
    had no solution and wrote latitude 0, longitude 0; the state jumped 4500 km. On the
    first frame, the whole episode would be relative to that point."""
    seq = Path(tartan_root) / "forest_00"
    _utm_odometry(seq)
    before = np.loadtxt(seq / config.CAMERA / "timestamps.txt")
    _lose_ins_fix(seq, *lost)

    recording = next(r for r in episodes(load_tartan(tartan_root)) if r.name == "forest_00")
    frames = aligned_frames(recording)
    kept = [i for i in range(len(before)) if not lost[0] <= i <= lost[1]]
    np.testing.assert_allclose([s.timestamp for s in frames], before[kept], atol=1e-6)
    states = np.stack([np.asarray(s.data[config.STATE]) for s in frames])
    np.testing.assert_allclose(states[:, 0], 0.26 * np.arange(len(kept)), atol=1e-4)
    assert "2 frame(s) without an INS solution" in capsys.readouterr().out


def test_a_recording_without_any_ins_solution_is_skipped(tartan_root, capsys):
    """Same defect, over a whole recording: skipped and named, like one that does not align."""
    _lose_ins_fix(Path(tartan_root) / "forest_00", 0, 5)
    _, counts = validate(load_tartan(tartan_root))
    assert counts[0] == 0 and counts[1] > 0
    assert "forest_00" in capsys.readouterr().out
