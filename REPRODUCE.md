# v1.0 Reproduction

Run the commands below from the repository root on Linux. If you are evaluating the released policy, prepare the checkpoint and environment, then go directly to [Evaluation and scoring](#evaluation-and-scoring). Training from scratch is optional.

## Prepare the epoch 71,950 checkpoint

The 211,018,146-byte checkpoint exceeds GitHub’s regular Git file limit and is hosted on the [v1.0 Release](https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/tag/v1.0). If you cloned the repository, run either command below. The script verifies an existing checkpoint and skips the download if its SHA-256 matches. Use the direct download command in a fresh checkout. If you extracted the submission ZIP with the checkpoint included, skip the download and run `verify` after installing the environment.

```bash
bash scripts/download_checkpoint.sh
curl -fL 'https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/download/v1.0/ar5_o30_epoch_071950_rank0.pth' -o checkpoints/ar5_o30_epoch_071950_rank0.pth && sha256sum -c checkpoints/SHA256SUMS
```

To download from a mirror, set `CHECKPOINT_URL`. The script still verifies the file against the [release checksum](checkpoints/SHA256SUMS). On macOS it can use `shasum -a 256`.

## Environment

The archived baseline ran on Ubuntu 22.04.3 with Python 3.8.20, Isaac Gym Preview 4, PyTorch 2.0.1+cu118 and CUDA 11.8. Training used four NVIDIA A100 40 GB GPUs. Replay and evaluation each use one available CUDA GPU. See the [recorded runtime versions](environment/runtime_versions.json).

On Linux x86-64, install a compatible NVIDIA driver, the CUDA 11.8 toolkit and a C++ toolchain. Download and unpack [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) separately. Set `ISAAC_GYM_ROOT` to the unpacked SDK directory that contains `python/setup.py`. The installer creates a virtual environment, installs the [locked dependencies](environment/requirements.txt) and the SDK, and builds PyTorch3D 0.7.4.

```bash
export ISAAC_GYM_ROOT=/absolute/path/to/isaacgym
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
bash environment/install.sh
bash scripts/reproduce.sh verify
```

The `verify` command checks the checkpoint’s SHA-256 and runs the CPU tests for trajectory registration and waypoint scoring. To use an existing Python 3.8.20 environment with the dependencies installed, set `SIMTOOLREAL_PYTHON` to its Python executable. Packaged models are under [assets](assets/). The [evaluation manifests](evaluation/manifests/) list the representative tasks, seeds and episodes.

## Training and replay

```bash
bash scripts/reproduce.sh train runs/ar5_o30_stage1 --epochs 71950 --save-every 25 --timeout 0
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh replay runs/native_preview --num-envs 4 --steps 600
```

The first command trains from random initialization with 6,144 environments per GPU (24,576 total). Use a new training output directory. It will contain the resolved configuration, per-epoch logs for all four ranks, rotating checkpoints and the procedural asset manifest. See the [training and evaluation configuration comparison](configs/train_vs_eval.md).

The second command replays the policy using the archived [training configuration](configs/train_71950_resolved.yaml) and [checkpoint manifest](checkpoints/checkpoint.json) by default. Add `--video` to record an example on a Vulkan-capable graphics device.

<a name="评估与统计"></a>

## Evaluation and scoring

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh smoke runs/stage1_smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh evaluate runs/formal_01 \
  --cases evaluation/manifests/formal_batch_01.json
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh evaluate runs/formal_02 \
  --cases evaluation/manifests/formal_batch_02.json
bash scripts/reproduce.sh score runs/formal_01 runs/formal_02 \
  --seeds evaluation/manifests/stage1_formal_30_rollouts.csv --output runs/formal_scored
```

The smoke test runs each of the 12 object–task combinations across the three selected tool categories for 12 control steps. The two case manifests specify each episode’s object, task, seed, initial pose, waypoint count, and asset and reference-trajectory hashes. Together they select 20 hammer and marker episodes and 10 eraser episodes. Within each batch, cases follow the archived order. The `source_index` field maps each case to its original 30-environment batch. Record the actual number of parallel environments when reporting a rerun, since the packaged subsets have different batch sizes.

The evaluator runs cases in manifest order and writes `cases.json`, `resolved_config.yaml`, `runtime_parity_gate.json`, `rollouts.jsonl`, `truth_trace.npz` and `render_states.npz`. The [selected tool models](assets/urdf/dextoolbench/) and [reference trajectories](assets/dextoolbench/trajectories/) are included in the repository.

The [1.50 cm evaluation configuration](configs/selection_formal_0_30_resolved.yaml) and [reset code](configs/initnoise.py) enable native PhysX aggregation, set the SAPG condition to 0 and apply joint-velocity observation noise of 0.01 rad/s. Each episode seed determines uniform reset perturbations of ±0.01 rad in joint position and ±0.01 rad/s in joint velocity. Runtime checks verify the AR5 gains, native aggregation, sensor noise, initial state and waypoint timer. Use `--group reorient --cases ...` with the corresponding case manifest to run the archived large-angle in-hand reorientation tasks.

The `score` command reads the raw evaluation directories and applies the geometric drop detector frame by frame. It writes `results.csv`, `failures.csv` and `per_episode.csv` to a new directory. The summaries report both the original geometric scores and scores truncated at the first detected drop. Completion time is computed from control steps at 60 Hz and averaged over completed trajectories only. Completion rates use 95% Wilson intervals. Pass a CSV with a `seed` column to `--seeds` to rescore selected episodes from larger archived batches.

### Reassess the 240 six-tool screening episodes

The packaged [initial_formal](evaluation/raw_logs/initial_formal/), [screen_0](evaluation/raw_logs/screen_0/) and [screen_1](evaluation/raw_logs/screen_1/) batches contain the per-episode logs and `truth_trace.npz` needed to verify geometric waypoint attainment across all 240 episodes. Rerunning the collision-envelope drop detector also requires the archived URDFs and collision meshes for the brush, spatula and screwdriver.

Set `ARCHIVE_ASSETS` to the complete asset root or a verified copy, then run the command below. The original evaluation used `/home/ubuntu/eval_isolated/simtoolreal_ar5_o30_stress_test_1p5cm_20261207/release/assets`.

```bash
bash scripts/reproduce.sh score evaluation/raw_logs/initial_formal \
  evaluation/raw_logs/screen_0 evaluation/raw_logs/screen_1 \
  --assets "$ARCHIVE_ASSETS" --output runs/screening240_drop_reassessment
```

[First-drop reassessment report](evaluation/summary/drop_reassessment/reassessment.md)
