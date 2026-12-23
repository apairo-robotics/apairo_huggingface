"""FoMo trajectories -> one LeRobotDataset, one episode per trajectory.

Three clocks meet here and apairo aligns them lazily: each frame is a real
camera image (default: the Basler, ``config.EXPORT_CAMERA``, whose frames come
every 100 ms) with its camera-clocked mask
(``config.TRAV_MASKS[camera]``), the twist command
in force at that instant (``previous`` on the ~50 Hz ``cmd_velocity``), and
the KISS-ICP pose *interpolated* at the image timestamp.

The dataset declares ``FPS`` and LeRobot derives every timestamp from
``frame_index / fps``. A camera whose measured cadence is not ``FPS`` is refused
(:func:`export_fps`); a frame that is dropped (no scan, hence no mask; no image;
no command in force) ends the episode, and the next frame starts a new one, so
no timestamp is ever off its image. ``meta/apairo_recordings.json`` maps the
episodes back to their trajectories.

Poses are re-expressed in ``base_link`` (+x forward) and relative to the first
pose of the episode, so every episode starts at the identity.
"""

from __future__ import annotations

import csv
import json
import logging
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image
from apairo_transform.interp import Se3Interp

from . import config
from .calibration import FOOTPRINT
from .labeling import load_poses, open_trajectory

FPS = 10
ROBOT_TYPE = "clearpath_warthog"
TASK = "drive the robot along the forest trail"
DOWNSCALE = 2                 # 1920x1200 -> 960x600
CADENCE_TOLERANCE = 0.01      # s; largest gap between an interval and 1 / FPS
MIN_FUTURE_PATH = 10.0        # m; frames with less path ahead (forward cameras) or behind (rear one) have no corridor
STATE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
ACTION_NAMES = ["linear_velocity", "angular_velocity"]
ENV_NAMES = ["snow_depth_m", "air_temperature_c"]

# A trajectory whose camera is saturated carries no image information (the
# Basler of 2025-01-29, -24 degC, is pure white). The decision is measured on
# the images of the exported camera, never taken from a list of names.
SATURATED_LEVEL = 250         # a pixel is saturated when all of R, G, B reach it
MAX_SATURATED_SHARE = 0.5     # exclude above this share of saturated pixels
QUALITY_SAMPLES = 50          # frames sampled evenly along the trajectory


def image_quality(traj_dir, camera: str = config.EXPORT_CAMERA, samples: int = QUALITY_SAMPLES) -> dict:
    """Mean intensity and saturated-pixel share over frames sampled evenly."""
    files = sorted((Path(traj_dir) / camera).glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no {camera} image under {traj_dir}")
    picks = [files[i] for i in np.linspace(0, len(files) - 1, min(samples, len(files))).astype(int)]
    means, saturated = [], []
    for f in picks:
        rgb = np.asarray(Image.open(f).convert("RGB"))
        means.append(rgb.mean())
        saturated.append((rgb >= SATURATED_LEVEL).all(axis=2).mean())
    return {"camera": camera, "frames": len(picks), "mean_intensity": float(np.mean(means)),
            "saturated_share": float(np.mean(saturated))}


def excluded(traj_dir, camera: str = config.EXPORT_CAMERA) -> bool:
    """True if ``camera`` is saturated on ``traj_dir`` (see :func:`image_quality`)."""
    return image_quality(traj_dir, camera)["saturated_share"] > MAX_SATURATED_SHARE


# ------------------------------------------------------------------ helpers

def _base_from_lidar(traj_dir: Path) -> np.ndarray:
    from .calibration import transforms

    return transforms(traj_dir)[("base_link", config.LIDAR)]


def _quat_xyzw(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_quat()


def _campbell_mean(path: Path, column: str) -> float:
    """Mean of one column of a Campbell logger table (header + 2 unit rows)."""
    if not path.exists():
        return float("nan")
    with path.open(newline="", encoding="latin-1") as f:
        rows = list(csv.reader(f))
    if len(rows) < 4 or column not in rows[0]:
        return float("nan")
    j = rows[0].index(column)
    values = []
    for row in rows[3:]:
        try:
            values.append(float(row[j]))
        except (ValueError, IndexError):
            pass
    return float(np.nanmean(values)) if values else float("nan")


def environment(traj_dir: Path) -> np.ndarray:
    """Snow depth (m) and air temperature (degC) over the trajectory."""
    meta = traj_dir / "metadata"
    snow_mm = _campbell_mean(meta / "snow_data.csv", "SDMS40_Depth_Avg")
    temp_c = _campbell_mean(meta / "meteo_data.csv", "T_probe_Avg")
    return np.array([snow_mm / 1000.0, temp_c], dtype=np.float32)


def _off_cadence(intervals: np.ndarray, fps: int = FPS) -> np.ndarray:
    """Distance of each interval (s) to the nearest whole number (>= 1) of periods."""
    steps = np.maximum(np.rint(intervals * fps), 1)
    return np.abs(intervals - steps / fps)


def export_fps(stamps: np.ndarray, fps: int = FPS) -> int:
    """``fps`` if the camera stamps (s) tick at that rate, else raise.

    The median interval must lie within ``CADENCE_TOLERANCE`` of ``1 / fps``,
    and every interval within it of a whole number of periods: LeRobot stamps
    frame ``i`` at ``i / fps``. A dropped frame (two periods or more) is
    accepted, :func:`episodes` cuts there; an irregular one is not.
    """
    stamps = np.sort(np.asarray(stamps, dtype=np.float64))
    if len(stamps) < 2:
        raise ValueError(f"{len(stamps)} camera frame(s): no interval to measure the fps from")
    dt = np.diff(stamps)
    off = _off_cadence(dt, fps)
    bad = int(np.argmax(off))
    if off[bad] > CADENCE_TOLERANCE or abs(np.median(dt) - 1.0 / fps) > CADENCE_TOLERANCE:
        raise ValueError(
            f"irregular camera cadence: interval {dt[bad]:.6f} s after stamp {stamps[bad]:.6f} "
            f"vs {1.0 / fps:.6f} s for {fps} fps (tolerance {CADENCE_TOLERANCE} s, "
            f"median interval {float(np.median(dt)):.6f} s)")
    return fps


def check_cadence(traj_dir, camera: str = config.EXPORT_CAMERA) -> int:
    """Refuse a trajectory whose ``camera`` does not tick at ``FPS`` (see :func:`export_fps`)."""
    path = Path(traj_dir) / config.TRAV_MASKS[camera] / "timestamps.txt"
    try:
        return export_fps(np.loadtxt(path, ndmin=1))
    except ValueError as exc:
        raise ValueError(f"{traj_dir}: {camera}: {exc}") from None


# ------------------------------------------------------------------- frames

def aligned(traj_dir, camera: str = config.EXPORT_CAMERA):
    """The synchronized view of one trajectory on the mask (camera) clock."""
    mask = config.TRAV_MASKS[camera]
    ds = open_trajectory(traj_dir, [mask, camera, "cmd_velocity", config.POSES])
    return ds.synchronize(
        reference=mask,
        method={
            camera: "nearest",                  # the mask's own image: same stamp
            "cmd_velocity": "previous",         # the command in force
            config.POSES: Se3Interp(),          # the pose at the image instant
        },
        tolerance=config.POSE_TOLERANCE,
    )


def image_key(camera: str) -> str:
    """LeRobot feature of a camera's image: ``front`` for the forward ZED X, ``rear`` for the Basler."""
    return "observation.images." + ("rear" if FOOTPRINT[camera] == "past" else "front")


def episodes(traj_dir, camera: str = config.EXPORT_CAMERA):
    """Yield the episodes of one trajectory, each an iterator of LeRobot frame
    dicts over a run of exported images ``1 / FPS`` apart (within
    ``CADENCE_TOLERANCE``)."""
    traj_dir = Path(traj_dir)
    sync = aligned(traj_dir, camera)
    lidar_from_base = np.linalg.inv(_base_from_lidar(traj_dir))
    ds_poses, poses_ts = load_poses(open_trajectory(traj_dir, [config.POSES]))
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ds_poses[:, :3, 3], axis=0), axis=1))])
    env = environment(traj_dir)
    stamps = np.asarray(sync.reference_timestamps, dtype=np.float64)
    here = np.interp(stamps, poses_ts, path)
    # The mask of a forward camera needs path ahead, the rear one path behind.
    ahead = here if FOOTPRINT[camera] == "past" else path[-1] - here
    kept = np.flatnonzero((np.abs(sync.time_offsets(camera)) <= 1e-3) & (ahead >= MIN_FUTURE_PATH))
    if not len(kept):
        return
    cuts = np.flatnonzero(np.abs(np.diff(stamps[kept]) - 1.0 / FPS) > CADENCE_TOLERANCE) + 1

    def episode(indices):
        origin = None
        for k in indices:
            sample = sync[int(k)]
            world_base = np.asarray(sample.data[config.POSES]) @ lidar_from_base
            if origin is None:
                origin = np.linalg.inv(world_base)
            pose = origin @ world_base
            image = Image.fromarray(np.asarray(sample.data[camera])[..., :3])  # ZED PNGs are RGBA
            mask = np.asarray(sample.data[config.TRAV_MASKS[camera]])
            if mask.ndim == 3:
                mask = mask[..., 0]
            size = (image.width // DOWNSCALE, image.height // DOWNSCALE)
            mask_small = np.asarray(Image.fromarray(mask).resize(size, Image.NEAREST))
            yield {
                image_key(camera): np.asarray(image.resize(size, Image.BILINEAR)),
                "observation.traversability_mask": np.repeat(mask_small[:, :, None], 3, axis=2),
                "observation.state": np.concatenate([pose[:3, 3], _quat_xyzw(pose[:3, :3])]).astype(np.float32),
                "observation.environment": env,
                "action": np.asarray(sample.data["cmd_velocity"], dtype=np.float32),
                "task": TASK,
            }

    for indices in np.split(kept, cuts):
        yield episode(indices)


def frames(traj_dir, camera: str = config.EXPORT_CAMERA):
    """Yield the LeRobot frame dicts of one trajectory, episode after episode."""
    for episode in episodes(traj_dir, camera):
        yield from episode


def features(height: int, width: int, camera: str = config.EXPORT_CAMERA) -> dict:
    return {
        image_key(camera): {
            "dtype": "video", "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
        # Lossless PNG: mp4 would corrupt the {0, 1, 255} label values.
        "observation.traversability_mask": {
            "dtype": "image", "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
        "observation.environment": {"dtype": "float32", "shape": (2,), "names": ENV_NAMES},
        "action": {"dtype": "float32", "shape": (2,), "names": ACTION_NAMES},
    }


def to_lerobot(traj_dirs, repo_id: str, *, camera: str = config.EXPORT_CAMERA, root=None,
               push: bool = False):
    """Write the trajectories to a LeRobotDataset.

    One episode per trajectory, cut where an exported frame is missing (see
    :func:`episodes`); a trajectory without any frame is skipped and named."""
    traj_dirs = [Path(t) for t in traj_dirs]
    for traj in traj_dirs:
        check_cadence(traj, camera)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    first = {traj: next(frames(traj, camera), None) for traj in traj_dirs}
    empty = [f"{t.parent.name}/{t.name}" for t, frame in first.items() if frame is None]
    if empty:
        logging.warning("skipping %d trajectories without a frame (less than %g m of path): %s",
                        len(empty), MIN_FUTURE_PATH, ", ".join(empty))
    kept = [t for t, frame in first.items() if frame is not None]
    if not kept:
        raise ValueError(f"no trajectory has a frame with {MIN_FUTURE_PATH:g} m of path to label")
    h, w, _ = first[kept[0]][image_key(camera)].shape
    dataset = LeRobotDataset.create(
        repo_id=repo_id, fps=FPS, features=features(h, w, camera),
        robot_type=ROBOT_TYPE, root=root,
    )
    index = []
    for traj in kept:
        first_episode = dataset.meta.total_episodes
        for episode in episodes(traj, camera):
            for frame in episode:
                dataset.add_frame(frame)
            dataset.save_episode()
        index.append({"recording": f"{traj.absolute().parent.name}/{traj.absolute().name}",
                      "episodes": list(range(first_episode, dataset.meta.total_episodes))})
    dataset.finalize()
    (Path(dataset.root) / "meta" / "apairo_recordings.json").write_text(json.dumps(index, indent=2))
    if push:
        dataset.push_to_hub()
    return dataset
