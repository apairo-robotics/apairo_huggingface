---
license: cc-by-4.0
task_categories:
  - robotics
tags:
  - LeRobot
  - lerobot
  - robotics
  - tartandrive
  - off-road
  - autonomous-driving
  - traversability
  - apairo
pretty_name: TartanDrive Off-Road Traversability (LeRobot format)
---

# TartanDrive Off-Road Traversability — LeRobotDataset

> **This dataset is a demonstration of a data pipeline.** All 55 episodes /
> ~124k frames were generated from raw, *asynchronous* TartanDrive 2.0 rosbags —
> **including a per-pixel traversability ground truth that does not exist in
> the raw data**: it is derived, self-supervised, from where the robot actually
> drove. The conversion is **~17 lines of channel→feature mapping** plus a
> ~100-line labeling composition of
> [`apairo_preprocess`](https://github.com/apairo-robotics/apairo_preprocess)
> primitives. Everything hard — loading multi-rate sensors, time-aligning them,
> cutting episodes, projecting between sensors — is done by
> [**apairo**](https://github.com/apairo-robotics/apairo) and its satellites.
> The interesting part isn't the data, it's *how little, and how clearly, it
> takes to get there.*

## The entire conversion

TartanDrive is an **asynchronous, multi-rate sensor rig**: camera, GPS odometry
and drive commands each tick on their own clock, one channel per file. LeRobot
wants the opposite — synchronous, per-episode frames with every modality
aligned. That gap is normally where a pile of brittle glue code lives.

apairo closes it on the read side, and the per-frame value ops are **standard
[`apairo_transform`](https://github.com/apairo-robotics/apairo_transform)
callables** — cast the command, take the pose out of the odometry row, leave the
image untouched — chained onto the synchronized view, plus one small pose op,
`RelativeTo`, that re-expresses the pose relative to the episode's first one:

```python
import numpy as np
from apairo import TartanKittiDataset, Compose
from apairo_transform import CastTo, ChannelSelect   # library transforms
from apairo_huggingface import RelativeTo            # pose relative to an origin, float64

synced = (TartanKittiDataset(root, keys=["image_left_color", "gps_odom", "cmd"])
          .synchronize(reference="image_left_color",       # multi-rate → camera clock
                       method="nearest", tolerance=0.1))
origin = synced[0].data["gps_odom"][:7]                    # the episode's first pose
frames = (synced
          .transform("gps_odom", Compose([ChannelSelect(range(7)),  # pose out of Odometry
                                          RelativeTo(origin),       # episode-relative, float64
                                          CastTo(np.float32)]), in_place=False)
          .transform("cmd", CastTo(np.float32), in_place=False))   # image_left_color: as-is
```

The whole export is then *load → align → copy → finalize*, because apairo
already did the loading, resampling and episode segmentation, and the frame is
pure naming:

```python
for recording in tartan.sequences:              # one recording = one episode
    for sample in aligned_frames(recording):    # the synchronized+transformed view above
        dataset.add_frame({
            "observation.images.front": sample.data["image_left_color"],
            "observation.state":        sample.data["gps_odom"],
            "action":                   sample.data["cmd"],
            "task": "drive off-road",
        })
    dataset.save_episode()
dataset.finalize()
```

No timestamp-matching loop, no per-sensor resampling, no episode bookkeeping —
`synchronize()` resamples every channel onto the camera clock (nearest within
±100 ms: the lidar-clocked mask sits up to ~50 ms from the camera tick) and the
value ops are library callables plus `RelativeTo`.
Full source: [`mappings.py`](https://github.com/apairo-robotics/apairo_huggingface/blob/main/src/apairo_huggingface/mappings.py).

**Full source, all open:**
[apairo_huggingface](https://github.com/apairo-robotics/apairo_huggingface)
(the exporter above) ·
[apairo](https://github.com/apairo-robotics/apairo) (the data layer) ·
[apairo_ros](https://github.com/apairo-robotics/apairo_ros)
(rosbags → `.apairo` layout). Reproduce with:

```bash
apairo-tartan-export --repo-id <you>/tartandrive_offroad --root /path/to/tartan
```

## What's in it

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("apairo-robotics/tartandrive_offroad")
frame = dataset[0]
frame["observation.images.front"]           # (H, W, 3) front camera
frame["observation.traversability_mask"]    # (3, H, W) float32 = PNG value / 255: 1 driven -> 0.0039, 0 lidar-seen -> 0.0, 255 unobserved -> 1.0
labels = (frame["observation.traversability_mask"][0] * 255).round().to(torch.uint8)   # back to 1 / 0 / 255
frame["observation.state"]                  # [x, y, z, qx, qy, qz, qw] pose, relative to the episode's first frame
frame["action"]                             # [linear, angular] raw drive command (not speeds)
frame["observation.source_time"]            # camera time of the frame, in seconds since the recording's first frame
```

| Feature | Shape | Source (TartanDrive channel) |
|---|---|---|
| `observation.images.front` | (H, W, 3) uint8 video | `image_left_color` — left colour camera |
| `observation.traversability_mask` | (H, W, 3) uint8 image | `trav_mask` — derived; `1` driven (traversable), `0` lidar points (no label information), `255` unobserved, or the whole frame when its scan has no INS pose |
| `observation.state` | (7,) float32 | `gps_odom` — pose `[x, y, z, qx, qy, qz, qw]` relative to the episode's first frame, in its body frame |
| `observation.source_time` | (1,) float64 | the camera timestamp the frame was resampled on, seconds since the recording's first stamp (kept absolute it would be rounded to 128 s by the float32 read); `timestamp` is `frame_index / fps` from 0 |
| `action` | (2,) float32 | `cmd` — `[linear, angular]`, the raw drive command as recorded: the linear part is 0 in most recordings and the angular part a normalised steering command, not m/s and rad/s |

- **fps**: 10 (camera clock) · **robot_type**: `tartandrive` (Yamaha Viking ATV)
  · **task**: `drive off-road`
- 55 recordings → 55 episodes, 123,786 synchronized frames.
- **State convention**: every episode starts at `[0, 0, 0, 0, 0, 0, 1]`; the
  pose of frame *k* is `T_first⁻¹ · T_k`, metres and an `xyzw` quaternion in
  the `gps_odom` body frame of the episode's first frame (the convention of the
  apairo RELLIS, FoMo and BEV exports). `gps_odom` positions are UTM-scale
  (x ≈ 4.5e6 m), where float32 spacing is 0.5 m; the first pose is subtracted
  in float64 before the float32 cast, so the stored state keeps sub-millimetre
  resolution.
- The mask is stored as lossless PNG (`image`), not mp4 (`video`): compression
  must not corrupt label values. Single channel replicated to RGB; read any one.
  `LeRobotDataset` returns it as float32 `(3, H, W)` divided by 255, so `== 1`
  selects the *unobserved* pixels; multiply by 255 and round (line above)
  before comparing to `1`, `0` or `255`.
- **Episodes ↔ recordings**: `meta/apairo_recordings.json` lists, for each
  recording, its episode indices. Join with the hand-labeled eval benchmark
  (`tartandrive_offroad_eval`) on the recording name and the nearest
  `observation.source_time` to its `timestamp` minus the recording's
  `source_time_origin` (in `meta/apairo_recordings.json`). A frame whose camera image is
  missing is skipped, and so is one recorded while the INS had no solution, so `timestamp` (`frame_index / fps`) is not the source time.
- The lidar *produces* the labels; it is not part of the published dataset.

## The traversability channel

![The driven corridor projected into the camera — real frame, real labels](trav_mask_overlay.jpg)

Where the robot drove is free ground truth. Per camera frame, on the nearest
lidar scan:

1. **Points** — lidar points inside the robot footprint swept along the
   *future* trajectory are traversable
   (`TraversabilityFromTrajectory`, look-ahead capped at 15 m of path). The
   future path is the vehicle's INS (`gps_odom`) looked up at the scan time,
   nothing estimated. Pose sources (INS, lidar odometry, the release's SLAM)
   agree within 5-10 cm 10 m ahead and drift apart to 1.2-1.5 m (p95) at
   40 m; 15 m keeps 99% of the traversable pixels of a 40 m cap. A frame whose
   scan has no INS pose (a hole in the INS rows, no INS solution, a jump beyond 20 m/s) is all
   `255`;
2. **Projection** — the scan projects into the rectified left camera
   (`LidarCameraProjection`; intrinsics = the multisense `P`, extrinsics
   composed from the upstream `extrinsics.yaml`);
3. **Mask** — point labels splat with nearest-depth-wins and a coarse z-buffer
   (`ImageMaskFromPointLabels`), then the **driven corridor** — the footprint
   ribbon interpolated along the future path — is rasterized on top as filled
   quads, occlusion-checked against the lidar returns.  The labeled passage is
   dense, not a set of lidar rings.

Labels are conservative by construction: `1` is *demonstrated* traversability
(the platform drove there), `0` marks the projected lidar points — measured,
no label information (hence the ring pattern) — and `255` is unobserved.
Reproduce with `apairo-tartan-label --root ...`;
the primitives are
[`apairo_preprocess`](https://github.com/apairo-robotics/apairo_preprocess),
the composition is
[`labeling.py`](https://github.com/apairo-robotics/apairo_huggingface/blob/main/src/apairo_huggingface/labeling.py).

## One raw dataset, many views

This LeRobotDataset is **one** slice of the raw recordings — the camera clock,
with pose and command attached. The same apairo dataset re-slices into other
views by changing `keys=` and `reference=`, again with no new loader code:

```python
from apairo import TartanKittiDataset

# Perception / terrain mapping: lidar clock, point clouds + nearest command
lidar = (TartanKittiDataset(root, keys=["velodyne_0", "cmd"])
         .synchronize(reference="velodyne_0", method="nearest", tolerance=0.1))
lidar[0].data["velodyne_0"]         # (N, 3) point cloud

# Vehicle dynamics: IMU clock (~10x the camera rate), no images to decode
dyn = (TartanKittiDataset(root, keys=["multisense_imu", "cmd"])
       .synchronize(reference="multisense_imu", method="nearest", tolerance=0.02))

# Action chunking / world models: causal windows over any view
chunks = dyn.window(size=8, reduce=stack, boundary="drop")
chunks[0].data["cmd"]               # (8, 2) command sequence

# Training: every view is already a torch-compatible Dataset
loader = torch.utils.data.DataLoader(dyn, batch_size=32, collate_fn=collate)
```

Each view is lazy (indices at construction, reads on access) and slots straight
into a `DataLoader` — or back into the exporter to publish as another
LeRobotDataset like this one. The single-slice-here / many-slices-there gap is
exactly the point: LeRobot fixes one schema, apairo yields as many as there are
uses.

## Source data

TartanDrive 2.0 was collected at Carnegie Mellon University's AirLab with a
modified Yamaha Viking ATV driven aggressively across diverse off-road terrain.
This export uses the **rosbag** distribution (not the pre-converted KITTI one),
keeping `/tf`, static calibration and per-channel `frame_id` intact.

## Citation

If you use this dataset, please cite TartanDrive 2.0:

```bibtex
@inproceedings{sivaprakasam2024tartandrive,
  title={TartanDrive 2.0: More Modalities and Better Infrastructure to Further Self-Supervised Learning Research in Off-Road Driving Tasks},
  author={Sivaprakasam, Matthew and Maheshwari, Parv and Castro, Mateo Guaman and Triest, Samuel and Nye, Micah and Willits, Steve and Saba, Andrew and Wang, Wenshan and Scherer, Sebastian},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2024}
}
```

## License

The original [TartanDrive dataset](https://theairlab.org/tartandrive-dataset/)
is explicitly released under
[CC BY 4.0](http://creativecommons.org/licenses/by/4.0/). TartanDrive 2.0 does
not state a separate data license (its repository's MIT license covers the
code); this conversion is published under CC BY 4.0 accordingly, with full
attribution to the AirLab authors above. The conversion code
([apairo_huggingface](https://github.com/apairo-robotics/apairo_huggingface))
is MIT.
