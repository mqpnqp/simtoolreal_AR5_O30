# 第一阶段复现

## 准备第 71,950 轮权重

权重文件有 211,018,146 字节，超过 GitHub 普通 Git 文件的 100 MB 限制，由 [v1.0 Release](https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/tag/v1.0) 单独托管。克隆仓库后，在仓库根目录任选下面一行。第一行会校验已有权重，哈希一致时跳过下载。第二行适用于尚未放入权重的目录。

```bash
bash scripts/download_checkpoint.sh
curl -fL 'https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/download/v1.0/ar5_o30_epoch_071950_rank0.pth' -o checkpoints/ar5_o30_epoch_071950_rank0.pth && sha256sum -c checkpoints/SHA256SUMS
```

下载脚本支持通过 `CHECKPOINT_URL` 指定镜像，仍使用仓库内冻结的 `checkpoints/SHA256SUMS` 校验。macOS 上脚本可自动使用 `shasum -a 256`。

## 环境

已归档的 71,950 基线使用 Ubuntu 22.04.3、Python 3.8.20、Isaac Gym Preview 4、PyTorch 2.0.1+cu118 和 CUDA 11.8。训练使用四张 NVIDIA A100 40 GB，推理和评估使用一张空闲 CUDA GPU。版本记录见 `environment/runtime_versions.json`。

在 Linux x86-64 上准备 NVIDIA 驱动、CUDA 11.8 工具链、C++ 编译工具和单独下载的 [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym)。安装脚本会用 `environment/requirements.txt` 安装依赖，注册 Isaac Gym SDK，随后编译 PyTorch3D 0.7.4。在根目录执行以下命令。

```bash
export ISAAC_GYM_ROOT=/absolute/path/to/isaacgym
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
bash environment/install.sh
bash scripts/reproduce.sh verify
```

`verify` 校验发布权重的 SHA-256，并运行轨迹配准和航点评分的 CPU 测试。可以通过 `SIMTOOLREAL_PYTHON` 使用已安装依赖的 Python 3.8.20 环境。训练和评估所用资产随 `assets/` 交付，代表任务种子与回合清单位于 `evaluation/manifests/`。从第一阶段 ZIP 解压的实体权重可直接用 `verify` 校验。从 Git 检出时，先执行上方的权重下载命令。

## 训练与推理

```bash
bash scripts/reproduce.sh train runs/ar5_o30_stage1 --epochs 71950 --save-every 25 --timeout 0
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh replay runs/native_preview --num-envs 4 --steps 600
```

训练从随机初始化开始，使用四卡和每卡 6,144 环境。输出包含 resolved config、四卡逐轮日志、模型轮转及程序化资产清单。训练输出目录要求为新目录。训练与选品的参数变化见 [配置对照](configs/train_vs_eval.md)。重放入口默认读取 `configs/train_71950_resolved.yaml` 与 `checkpoints/checkpoint.json`，可选 `--video` 在 Vulkan 图形设备上导出定性示例。

## 评估与统计

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh smoke runs/stage1_smoke
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh evaluate runs/formal_01 \
  --cases evaluation/manifests/formal_batch_01.json
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh evaluate runs/formal_02 \
  --cases evaluation/manifests/formal_batch_02.json
bash scripts/reproduce.sh score runs/formal_01 runs/formal_02 \
  --seeds evaluation/manifests/stage1_formal_30_rollouts.csv --output runs/formal_scored
```

冒烟启动三类工具的全部 12 个对象–任务组合，各执行 12 个控制步。正式回合的 JSON 清单记载对象、任务、种子、初始位姿、航点数和资产/参考轨迹哈希。精简版按源批次的顺序选入锤子与马克笔 20 回合、橡皮 10 回合，通过 `source_index` 关联各自 30 环境的原批次。评估入口按清单顺序执行，写出 `cases.json`、`resolved_config.yaml`、`runtime_parity_gate.json`、`rollouts.jsonl`、`truth_trace.npz` 与 `render_states.npz`。选定工具模型位于 `assets/urdf/dextoolbench/`，参考轨迹位于 `assets/dextoolbench/trajectories/`。精简版的并行环境数与历史批次不同，报告结果时记录实际环境数。

`configs/selection_formal_0_30_resolved.yaml` 为 1.50 cm 几何评估的可移植配置。它与 `configs/initnoise.py` 一同生效，使用原生 PhysX 聚合、SAPG 0、0.01 rad/s 关节速度观测噪声与逐回合 ±0.01 rad / rad/s 位置及速度复位扰动。运行时门禁核对 AR5 增益、原生聚合、传感噪声、初始状态和航点计时。可用 `--group reorient --cases ...` 运行归档的大幅手内任务。

`score` 读取原始评估目录，用逐帧几何分离条件重评，并在新目录生成 `results.csv`、`failures.csv` 与 `per_episode.csv`。汇总同时给出原始几何和首次掉手终止口径。完成时间按 60 Hz 计算，仅统计整轨完成样本。整轨完成率区间采用 95% Wilson。用 `--seeds` 指向含 `seed` 列的 CSV 可从较大的归档批次复算所选回合。

包内三批 [initial_formal](evaluation/raw_logs/initial_formal/)、[screen_0](evaluation/raw_logs/screen_0/) 和 [screen_1](evaluation/raw_logs/screen_1/) 的 `truth_trace.npz` 与逐回合日志可直接验证六类 240 回合的几何判据。若要重新运行全部 240 回合的包络掉手算法，用 `--assets` 传入含全部模型的归档资产根目录，其中需额外提供刷子、铲子和螺丝刀的归档 URDF 及其碰撞网格。原评估使用的归档资产根目录为 `/home/ubuntu/eval_isolated/simtoolreal_ar5_o30_stress_test_1p5cm_20261207/release/assets`。

以下命令从解压根目录运行，`ARCHIVE_ASSETS` 指向上面标出的完整资产目录或其校验副本。

```bash
bash scripts/reproduce.sh score evaluation/raw_logs/initial_formal \
  evaluation/raw_logs/screen_0 evaluation/raw_logs/screen_1 \
  --assets "$ARCHIVE_ASSETS" --output runs/screening240_drop_reassessment
```

[首次掉手重评报告](evaluation/summary/drop_reassessment/reassessment.md)
