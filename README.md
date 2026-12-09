> **Language:** English (Default) | [简体中文](README.zh.md)

# SimToolReal Asset Transfer & Reproducibility on Linker AR5 + O30

This repository adapts SimToolReal to the Linker dual-arm workbench for tabletop tool grasping, pose tracking and in-hand reorientation. One generalist policy controls the right AR5 arm and hand. The left arm and hand remain parked. O30 is the project name for the hand. The simulated right-hand asset is the LinkerHand O30i (`urdf_0803-right`).

<p align="center">
  <img src="assets/gifs/09_claw_hammer_swing_down.gif" alt="Claw hammer grasping and pose tracking" width="48%">
  <img src="assets/gifs/21_flat_spatula_flip_over.gif" alt="Flat spatula grasping and flipping" width="48%">
</p>

Representative simulation rollouts of the released v1.0 policy: claw hammer grasping and pose tracking (left), and flat spatula grasping and flipping (right).

## Preparing the epoch 71,950 checkpoint

The [v1.0 Release](https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/tag/v1.0) hosts the 211,018,146-byte checkpoint, which exceeds GitHub’s regular Git file limit. From the repository root, run either command. The script checks an existing checkpoint and skips the download if its digest matches. The curl command is for a fresh checkout.

```bash
bash scripts/download_checkpoint.sh
curl -fL 'https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/download/v1.0/ar5_o30_epoch_071950_rank0.pth' -o checkpoints/ar5_o30_epoch_071950_rank0.pth && sha256sum -c checkpoints/SHA256SUMS
```

Expected SHA-256: `726e883c24fb3a2baeed72fd2207dede2b7d22260d96b4fd908e7a5eaf2b0609`. Set `CHECKPOINT_URL` to use a mirror. Verification still uses the frozen [checksum](checkpoints/SHA256SUMS). On macOS the script can use `shasum -a 256`.

**Version status.** Continued training with latency enabled and a refactored reward function is in progress. The updated policy will be released as `v2.0` after evaluation. The results below are for the frozen `v1.0` policy.

## Project overview, environment and evaluation

### Baseline and selected tasks

The Stage 1 policy is frozen at **epoch 71,950**. It drives 7 arm joints and 20 hand joints on the right. The reference implementation was checked out at `9f17516b9fbf…` and the selection evidence at `c784080170d…`. See the [source](src/) and [evaluation guide](REPRODUCE.md#evaluation-and-scoring).

| Tool | Object | Trajectory |
|---|---|---|
| Claw hammer | `claw_hammer` | `swing_down` |
| Marker | `sharpie_marker` | `write_c` |
| Handled eraser | `handle_eraser` | `wipe_smile` |

### Baseline environment

| Component | Recorded version or setting |
|---|---|
| OS | Ubuntu 22.04.3 LTS, Linux x86-64 |
| Python | 3.8.20 |
| Simulator | Isaac Gym Preview 4 (`1.0rc4`), GPU PhysX |
| CUDA / driver | CUDA Toolkit 11.8, PyTorch CUDA 11.8 build, NVIDIA driver 580.178.04 |
| PyTorch | `2.0.1+cu118`, PyTorch3D 0.7.4 |
| Training hardware | 4 × NVIDIA A100-PCIE-40GB, 6,144 environments per GPU, 24,576 in total |

[Recorded runtime](environment/runtime_versions.json) · [Locked dependencies](environment/requirements.txt) · [Installation and reproduction](REPRODUCE.md)

### Capabilities and evaluation scope

The policy lifts tools from the table and tracks a sequence of target poses. The [asset registry](evaluation/manifests/stage1_asset_registry.csv) and [smoke tests](evaluation/manifests/stage1_smoke_120.csv) cover all 12 object–trajectory pairs across the three selected categories. The [in-hand trials](evaluation/summary/inhand_summary.json) measure motion relative to the palm for the hammer and marker.

The 1.50 cm evaluation measures geometric waypoint attainment. Timeouts and slip flags are retained in the [raw evidence](evaluation/raw_logs/source_receipts.json). See the [runtime checks](evaluation/manifests/initnoise_runtime_gates.json). Earlier contact audits that included the brush are archived separately. Observation and action delays were disabled in [baseline training](configs/train_71950_resolved.yaml), and the object-state queue returned the current sample. See [third-party attribution](ATTRIBUTION.md).

### Changes to SimToolReal and the Linker assets

**Policy and control.** The [environment](src/isaacgymenvs/tasks/simtoolreal/env.py) maps the 27 actions in Gym joint order and defines the palm frame, five fingertips and target keypoints for AR5 + O30. Training retains the keypoint and lift objectives, PPO/SAPG and an asymmetric actor–critic with 134 actor inputs and 156 critic inputs. Reset and control targets respect the coupled J6/J7 limits and tabletop interference checks. Training required 10 consecutive steps near the goal. The reported evaluation credits a waypoint on one qualifying step. See the [implementation differences](docs/simtoolreal_diff.md).

**Robot assets.** The right AR5 08 + O30 uses revised Link5/Link7 convex decomposition and collision filtering, giving 252 PhysX collision shapes. J5–J7 use Kp/Kd of `175/10`, with J7 centered at its nominal start and subject to the coupled wrist limits. J1–J4 used `1000/4` in [training](configs/train_71950_resolved.yaml) and measured `600/40` with native PhysX aggregation in the [evaluation](configs/selection_formal_0_30_resolved.yaml). See the [asset and joint mapping](docs/asset_and_mapping.md) for mounting geometry and commands.

### Training reward and the 2 cm benchmark

| Training reward | Task Progress at 2 cm |
|:---:|:---:|
| <img src="assets/figures/training_reward.png" alt="Training reward versus environment steps" width="430"> | <img src="assets/figures/task_progress_2cm.png" alt="Task Progress versus environment steps at 2 cm tolerance" width="430"> |

The right-hand plot uses a **2.0 cm (0.02 m)** waypoint tolerance. All evaluation tables below use **1.50 cm**.

### Six-tool screening at 1.50 cm

A waypoint counts when the **maximum scoring keypoint error is ≤1.50 cm on a single control step**. The 600-step timer resets at each reached waypoint. Task Progress is the fraction of waypoints reached, averaged with equal weight per episode. Screening used native PhysX aggregation, SAPG condition `0.0` and joint-velocity observation noise of `0.01 rad/s`. Each episode seed determines uniform initial joint perturbations of ±0.01 rad in position and ±0.01 rad/s in velocity. Positions are clipped to hard joint limits. Native reset noise in the YAML is zero to avoid applying noise twice. See the [execution protocol](REPRODUCE.md#evaluation-and-scoring) and [reset implementation](configs/initnoise.py).

Each of six categories contributed 2 objects × 2 trajectories × 10 episodes. These **240 screening episodes** exclude the independent retests.

| Tool category | Mean Task Progress | Full trajectories completed |
|---|---:|---:|
| Hammer | 93.59% | 36/40 |
| Marker | 85.22% | 30/40 |
| Eraser | 86.76% | 24/40 |
| Spatula | 74.52% | 21/40 |
| Brush | 57.35% | 12/40 |
| Screwdriver | 68.79% | 10/40 |
| **Overall** | **77.70%** | **133/240** |

[Six-tool comparison](evaluation/summary/drop_reassessment/six_tool_comparison.csv) · [Episode data and seeds](evaluation/manifests/epoch71950_selection_and_retest_seeds.csv)

#### Reassessment at the first detected drop

The same 240 episodes were rescored from archived **60 Hz PhysX ground truth**. Only waypoints reached before the first drop were credited. Episode seeds, tolerance, timeout and waypoint denominators were unchanged.

| Tool category | Mean Task Progress | Full trajectories completed | Stopped early on drop |
|---|---:|---:|---:|
| Hammer | 79.21% | 28/40 | 12/40 |
| Marker | 80.51% | 27/40 | 13/40 |
| Eraser | 84.82% | 22/40 | 14/40 |
| Spatula | 74.52% | 21/40 | 5/40 |
| Brush | 52.57% | 11/40 | 20/40 |
| Screwdriver | 49.74% | 3/40 | 36/40 |
| **Overall** | **70.23%** | **112/240** | **100/240** |

Early termination reduced mean progress from **77.70% to 70.23%** and full completions from **133/240 to 112/240**. A drop ended **100/240** episodes early.

**Drop criterion.** At each frame, the measured 27 joint angles and palm and tool poses define the outer envelopes of the hand and tool collision parts. After lift, the lower bound on hand–tool separation must first be ≤5 mm, then stay ≥10 mm for 12 consecutive control steps. At least one of the following must hold in that window.

- **Falling tool.** The tool center descends by at least 2.5 cm, with a descent greater than 0.35 mm in at least 8 of the 11 frame intervals.
- **Tool on the table, target in the air.** The lowest tool mesh vertex within the tabletop footprint lies between −1.5 and +1.2 cm relative to the table, and the target mesh bottom is at least 2.5 cm above the table.
- **Stationary tool, retreating palm.** The tool bottom lies in that same height band, the maximum tool displacement from the first frame is ≤0.8 cm, and the palm moves ≥2.0 cm from first to last frame.

An independent world-height rule terminates an episode immediately if the tool origin falls below 0.10 m in world Z after lift. The traces measure geometric separation and motion. They contain no per-finger contact forces or release-intent labels. [Reassessment report](evaluation/summary/drop_reassessment/reassessment.md) · [Comparison CSV](evaluation/summary/drop_reassessment/six_tool_comparison.csv) · [First-drop frames by episode](evaluation/summary/drop_reassessment/per_episode.csv)

#### Three formal tasks on 30 independent retests

Each selected trajectory used 10 held-out seeds. Completion time averages successful episodes only, using `end_step / 60 Hz`. Intervals are 95% Wilson intervals for the full-trajectory completion rate.

| Selected task | Mean Task Progress | Full trajectories completed | Completion rate, 95% CI | Mean time to completion | Incomplete episodes |
|---|---:|---:|---:|---:|---|
| Claw hammer `swing_down` | 97.57% | 8/10 | 49.02%–94.33% | 18.02 s | 1 timeout without a slip flag, 1 timeout with a slip flag |
| Marker `write_c` | 100.00% | 10/10 | 72.25%–100.00% | 8.27 s | 0 |
| Handled eraser `wipe_smile` | 96.55% | 8/10 | 49.02%–94.33% | 13.40 s | 1 timeout without a slip flag, 1 timeout with a slip flag |
| **Overall** | **98.04%** | **26/30** | **70.32%–94.69%** | **12.85 s** | **4** |

The three tasks achieved **26/30 full completions (86.67%)** and **98.04% mean Task Progress**. First-drop rescoring stopped two incomplete episodes earlier and left both aggregate metrics unchanged. All four original failures were waypoint timeouts. Hammer seed `128105024` and eraser seed `128101003` had no drop flag. Hammer seed `128105027` and eraser seed `128101024` had a slip flag. All 30 seeds map to episodes from two archived retest batches. [Formal episodes](evaluation/manifests/stage1_formal_30_rollouts.csv) · [Results](evaluation/summary/results.csv) · [Failures](evaluation/summary/failures.csv) · [Raw log receipts](evaluation/raw_logs/source_receipts.json)

### Visual demonstrations and reproduction index

#### Representative successful episodes across all six categories

<p>
  <img src="assets/gifs/09_claw_hammer_swing_down.gif" alt="Claw hammer swing down" width="31%">
  <img src="assets/gifs/14_sharpie_marker_write_c.gif" alt="Marker write C" width="31%">
  <img src="assets/gifs/08_handle_eraser_wipe_smile.gif" alt="Handled eraser wipe smile" width="31%">
</p>

<p>
  <img src="assets/gifs/21_flat_spatula_flip_over.gif" alt="Flat spatula flip over" width="31%">
  <img src="assets/gifs/03_red_brush_sweep_forward.gif" alt="Red brush sweep forward" width="31%">
  <img src="assets/gifs/18_long_screwdriver_spin_vertical.gif" alt="Long screwdriver spin vertically" width="31%">
</p>

All six GIFs cover complete geometrically successful episodes. The 32° front elevated view focuses on the working hand and the left side of the tabletop. The parked arm remains in the scene, with its outer segments outside the close-up frame.

`V/` denotes the server archive `/home/ubuntu/eval_isolated/traj24_tracking_success_videos_20261208/`. Episodes are zero-indexed and frames are one-indexed. The [media manifest](docs/media_reproduction_manifest.json) and [reproduction guide](docs/media_reproduction.md) identify packaged files, archived originals, hashes and seeds.

| Tool / task | Media | Source video / episode / frames | Seed | Evaluation config | Raw log and ground truth | GIF export |
|---|---|---|---:|---|---|---|
| Claw hammer swing down | [GIF](assets/gifs/09_claw_hammer_swing_down.gif) | `V/videos/09_claw_hammer_swing_down.mp4`, ep. 9, video frames 1–439, control frames 1–877 | `120872959` | [resolved_config.yaml](evaluation/raw_logs/initial_formal/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/initial_formal/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/initial_formal/truth_trace.npz) | [15 fps export](docs/media_reproduction.md#gif-导出) |
| Marker write C | [GIF](assets/gifs/14_sharpie_marker_write_c.gif) | `V/videos/14_sharpie_marker_write_c.mp4`, ep. 28, video frames 1–205, control frames 1–410 | `120872978` | [resolved_config.yaml](evaluation/raw_logs/initial_formal/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/initial_formal/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/initial_formal/truth_trace.npz) | [15 fps export](docs/media_reproduction.md#gif-导出) |
| Handled eraser wipe smile | [GIF](assets/gifs/08_handle_eraser_wipe_smile.gif) | `V/videos/08_handle_eraser_wipe_smile.mp4`, ep. 92, video frames 1–372, control frames 1–743 | `128103092` | [resolved_config.yaml](evaluation/raw_logs/screen_0/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/screen_0/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/screen_0/truth_trace.npz) | [15 fps export](docs/media_reproduction.md#gif-导出) |
| Flat spatula flip over | [GIF](assets/gifs/21_flat_spatula_flip_over.gif) | `V/videos/21_flat_spatula_flip_over.mp4`, ep. 86, video frames 1–389, control frames 1–777 | `128104086` | [resolved_config.yaml](evaluation/raw_logs/screen_1/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/screen_1/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/screen_1/truth_trace.npz) | [15 fps export](docs/media_reproduction.md#gif-导出) |
| Red brush sweep forward | [GIF](assets/gifs/03_red_brush_sweep_forward.gif) | `V/videos/03_red_brush_sweep_forward.mp4`, ep. 61, video frames 1–526, control frames 1–1052 | `128103061` | [resolved_config.yaml](evaluation/raw_logs/screen_0/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/screen_0/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/screen_0/truth_trace.npz) | [15 fps export](docs/media_reproduction.md#gif-导出) |
| Long screwdriver spin vertically | [GIF](assets/gifs/18_long_screwdriver_spin_vertical.gif) | `V/videos/18_long_screwdriver_spin_vertical.mp4`, ep. 14, video frames 1–1285, control frames 1–2570 | `128101014` | [resolved_config.yaml](evaluation/raw_logs/selection_formal/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/selection_formal/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/selection_formal/truth_trace.npz) | [12 fps export](docs/media_reproduction.md#gif-导出) |

#### Large-angle in-hand reorientation

The [marker close-up](docs/media_reproduction.md#马克笔重定向视频复现) shows `sharpie_marker/custom_reorient_90deg`, seed `120873963`, episode 13. All 195 control frames are preserved. The 1600×1200 video runs at 30 fps, half speed, for 6.50 s. Frames 131–191 correspond to 4.33–6.33 s of playback. Across that window the tool rotated **77.00°** and translated **1.33 cm** relative to the palm. Maximum TCP displacement was **2.25 cm**.

The [marker batch](evaluation/raw_logs/marker_inhand/) contains `rollouts.jsonl`, `truth_trace.npz`, `render_states.npz` and `inhand_state_initnoise_0p01.npz`. Use the [trial seeds](evaluation/manifests/smoke_and_inhand_seeds.csv), [kinematics](evaluation/summary/inhand_summary.json), [batch YAML](evaluation/raw_logs/marker_inhand/resolved_config.yaml) and [render instructions](docs/media_reproduction.md#马克笔重定向视频复现) to reproduce the footage from the recorded states.
