# SimToolReal Asset Transfer & Reproducibility on Linker AR5 + O30
An open, reproducible simulation migration and benchmarking effort adapting the SimToolReal object-centric dexterous manipulation framework to the Linker AR5 7-DoF arm and LinkerHand O30 20-DoF dexterous hand on the Linker dual-arm workbench. Designed for researchers and practitioners without prior internal challenge context, this repository establishes a verified baseline checkpoint (epoch 71,950), standardized evaluation and drop-reassessment protocols, kinematics/collision mappings, and replayable rollouts for bimanual-benchmarked, single-arm dexterous tool manipulation and in-hand reorientation.


## 准备第 71,950 轮权重

权重文件由 [v1.0 Release](https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/tag/v1.0) 单独托管。克隆仓库后，在仓库根目录任选下面一行。第一行会校验已有权重，哈希一致时跳过下载。第二行适用于尚未放入权重的目录。

```bash
bash scripts/download_checkpoint.sh
curl -fL 'https://github.com/mqpnqp/simtoolreal_AR5_O30/releases/download/v1.0/ar5_o30_epoch_071950_rank0.pth' -o checkpoints/ar5_o30_epoch_071950_rank0.pth && sha256sum -c checkpoints/SHA256SUMS
```

下载脚本支持通过 `CHECKPOINT_URL` 指定镜像，仍使用仓库内冻结的 `checkpoints/SHA256SUMS` 校验。macOS 上脚本可自动使用 `shasum -a 256`。

Continued training with latency and refactored rewards is currently in progress and will be released as v2.0 after evaluation.


## 第一部分 项目总览、环境与评估

### 项目与版本

本项目面向挑战第一阶段，在 Linker 工作台上使用同一套 AR5 + O30 通用策略抓取工具并跟踪目标位姿。策略基线冻结在 **第 71,950 轮**，右侧控制 **7 个臂关节 + 20 个手关节**，左臂和左手以固定停靠几何保留在场景中。参考实现检出为 `9f17516b9fbf…`，选品证据固定于 `c784080170d…`。参考源码（[src](src/)） · 选品归档（[REPRODUCE.md](REPRODUCE.md#评估与统计)）

| 工具 | 对象 | 轨迹 |
|---|---|---|
| 羊角锤 | `claw_hammer` | `swing_down` |
| 马克笔 | `sharpie_marker` | `write_c` |
| 带柄橡皮 | `handle_eraser` | `wipe_smile` |

本文的相对链接以解压后的 `stage1_submission/` 为根。`B/` 和 `C/` 用于标识外部服务器档案，完整路径见第二部分。

### 基线环境

| 项目 | 版本与配置 |
|---|---|
| 操作系统 | Ubuntu 22.04.3 LTS，Linux x86-64 |
| Python | 3.8.20 |
| 仿真后端 | Isaac Gym Preview 4（`1.0rc4`），GPU PhysX |
| CUDA / 驱动 | PyTorch 对应 CUDA 11.8（`cu118`），CUDA Toolkit 11.8，NVIDIA 驱动 580.178.04 |
| PyTorch | `2.0.1+cu118`，PyTorch3D 0.7.4 |
| GPU | 训练使用 4 × NVIDIA A100-PCIE-40GB，每卡 6,144 环境，共 24,576 环境 |

运行时版本（[runtime_versions.json](environment/runtime_versions.json)） · 依赖锁定（[requirements.txt](environment/requirements.txt)） · 复现说明（[REPRODUCE.md](REPRODUCE.md)）

### 功能实现与口径边界

- **核心能力**：支持从桌面抓取和抬升工具、使用同一通用策略跟踪离散目标位姿，并输出几何航点进度。选定三类的 12 个对象–轨迹组合均有启动冒烟记录，锤子和马克笔具有手内相对运动记录。三类注册表（[stage1_asset_registry.csv](evaluation/manifests/stage1_asset_registry.csv)） · 启动冒烟（[stage1_smoke_120.csv](evaluation/manifests/stage1_smoke_120.csv)） · 手内几何记录（[inhand_summary.json](evaluation/summary/inhand_summary.json)）
- **评估与数据口径**：当前评估统计以 `1.50 cm` 几何容差为判定标准，重点反映轨迹跟踪与航点到达能力；未完成回合的超时与滑脱标记均已如实记录，未做删减。运行时门禁（[initnoise_runtime_gates.json](evaluation/manifests/initnoise_runtime_gates.json)） · 原始证据索引（[source_receipts.json](evaluation/raw_logs/source_receipts.json)）
- **训练与仿真边界**：第 71,950 轮训练配置中关闭了观测和动作延迟（物体状态队列为当前样本），主控制侧为右侧单臂加灵巧手，左侧为固定停靠几何；早期含刷子的严格接触审计日志与当前入选三项分开归档。历史训练配置（[train_71950_resolved.yaml](configs/train_71950_resolved.yaml)） · 资产与映射（[asset_and_mapping.md](docs/asset_and_mapping.md)） · [第三方许可](ATTRIBUTION.md)

### SimToolReal 代码与 Linker 资产改动

**SimToolReal 代码** 将动作映射适配为 AR5 + O30 的 27 维，按 Gym 关节顺序驱动，重接手掌参考系、五指尖和目标关键点。保留基于关键点与抬升的目标训练、PPO/SAPG 和非对称 Actor–Critic（Actor 134 维，Critic 156 维）。复位与控制目标加入 J6/J7 联合限位和桌面干涉检查。第 71,950 轮训练判据为连续 10 步，本页展示的几何评估采用单步航点判据。代码差异（[simtoolreal_diff.md](docs/simtoolreal_diff.md)） · 动作与观测（[env.py](src/isaacgymenvs/tasks/simtoolreal/env.py)）

**Linker 资产** 使用右侧 AR5 08 + O30 以及带停靠左臂的工作台。调整腕部 Link5/Link7 碰撞凸分解和过滤，最终机器人为 252 个 PhysX 碰撞形状。腕部采用 `175/10`，J7 名义起姿居中并采用 J6/J7 联合限位。第 71,950 轮训练使用 J1–J4 `1000/4`，本页几何评估启用原生 PhysX 聚合并实测 J1–J4 `600/40`。腕部安装与命令映射以归档仿真资产为准。机器人与工作台资产（[asset_and_mapping.md](docs/asset_and_mapping.md)） · 训练配置（[train_71950_resolved.yaml](configs/train_71950_resolved.yaml)） · 评估配置（[selection_formal_0_30_resolved.yaml](configs/selection_formal_0_30_resolved.yaml)）

### 训练曲线与 2 cm 评估

| 训练奖励 | Task Progress（2 cm 评估口径） |
|:---:|:---:|
| <img src="assets/figures/training_reward.png" alt="训练奖励随环境步数变化" width="430"> | <img src="assets/figures/task_progress_2cm.png" alt="2 cm 评估口径下的 Task Progress 随环境步数变化" width="430"> |

右图采用 **2.0 cm（0.02 m）** 几何到达容差。下方表格采用 **1.50 cm** 容差。

### 1.50 cm 评估与六类工具结果

每个航点以单个控制步的**最大评分关键点误差 ≤1.50 cm** 判定几何到达，每航点最多 600 步，达标后计时清零。Task Progress 为该回合已达航点数除以总航点数，再按回合等权平均。选品评估采用原生 PhysX 聚合、SAPG `0.0` 和 `0.01 rad/s` 关节速度观测噪声。实际复位按逐回合种子施加位置与速度各 `±0.01` 的扰动，单位分别为 rad 和 rad/s，关节位置受硬限位约束；YAML 内原生复位噪声置零以避免重复施加。配置与执行口径（[REPRODUCE.md](REPRODUCE.md#评估与统计)） · 复位扰动实现（[initnoise.py](configs/initnoise.py)）

六类筛选每类为 2 个对象 × 2 条轨迹 × 10 回合。以下统计第 71,950 轮权重的 **240 个筛选回合**，独立复测另计。

| 工具类别 | 平均 Task Progress | 几何整轨完成 |
|---|---:|---:|
| 锤子 | 93.59% | 36/40 |
| 马克笔 | 85.22% | 30/40 |
| 橡皮 | 86.76% | 24/40 |
| 铲子 | 74.52% | 21/40 |
| 刷子 | 57.35% | 12/40 |
| 螺丝刀 | 68.79% | 10/40 |
| **六类总体** | **77.70%** | **133/240** |

六类筛选汇总（[six_tool_comparison.csv](evaluation/summary/drop_reassessment/six_tool_comparison.csv)） · 第 71,950 轮逐回合数据和种子（[epoch71950_selection_and_retest_seeds.csv](evaluation/manifests/epoch71950_selection_and_retest_seeds.csv)）

#### 首次掉手即终止重评（六类，240 回合）

沿用第 71,950 轮同一批筛选回合，以已归档的 **60 Hz PhysX 真值**逐帧重评。触发后只计入此前通过的航点。逐回合种子、**1.50 cm** 单步最大关键点误差、每航点 **600 步**超时和进度分母沿用原评估。

| 工具类别 | 平均 Task Progress | 几何整轨完成 | 掉手提前终止 |
|---|---:|---:|---:|
| 锤子 | 79.21% | 28/40 | 12/40 |
| 马克笔 | 80.51% | 27/40 | 13/40 |
| 橡皮 | 84.82% | 22/40 | 14/40 |
| 铲子 | 74.52% | 21/40 | 5/40 |
| 刷子 | 52.57% | 11/40 | 20/40 |
| 螺丝刀 | 49.74% | 3/40 | 36/40 |
| **六类总体** | **70.23%** | **112/240** | **100/240** |

按下述判据截断后，平均 Task Progress 从原始几何口径的 **77.70% 降至 70.23%**，几何整轨完成从 **133/240 降至 112/240**。共 **100/240** 回合提前终止。

**掉手判据**　利用 27 维实测关节角及手掌和工具位姿，逐帧重建整手与工具各碰撞部件的外包络。回合抬起后曾出现包络距离下界 **≤5 mm** 的接近状态，随后间距下界须连续 **12 个控制步 ≥10 mm**，并在该窗口满足以下任一条件。

- **下坠**。工具中心下降至少 **2.5 cm**，11 个相邻帧间隔中至少 8 个的单步下降超过 **0.35 mm**。
- **落桌、目标仍在空中**。桌面平面范围内的最低工具网格顶点距桌面 **−1.5 至 +1.2 cm**，且目标网格底部高出桌面至少 **2.5 cm**。
- **工具停住、手掌撤离**。工具底部落在同一桌面高度带内，窗口内相对首帧的最大工具位移 **≤0.8 cm**，同时手掌首末帧位移 **≥2.0 cm**。

另保留世界掉落直判。抬起后工具原点的世界 Z 坐标 **<0.10 m** 时立即终止。该筛选档案记录几何分离和运动证据。逐指接触力与释放意图未在这批筛选日志中采集。[重评报告](evaluation/summary/drop_reassessment/reassessment.md) · [六类汇总 CSV](evaluation/summary/drop_reassessment/six_tool_comparison.csv) · [逐回合首次掉手帧](evaluation/summary/drop_reassessment/per_episode.csv)

三项入选轨迹各使用 10 个独立复测种子。用时仅取完成回合，按 `end_step / 60 Hz` 换算。置信区间为整轨完成率的 95% Wilson 区间。

| 入选任务 | 平均 Task Progress | 几何整轨完成 | 完成率 95% CI | 平均完成用时 | 未完成 |
|---|---:|---:|---:|---:|---|
| 羊角锤 `swing_down` | 97.57% | 8/10 | 49.02%–94.33% | 18.02 s | 几何超时 1、带滑脱标记的超时 1 |
| 马克笔 `write_c` | 100.00% | 10/10 | 72.25%–100.00% | 8.27 s | 0 |
| 带柄橡皮 `wipe_smile` | 96.55% | 8/10 | 49.02%–94.33% | 13.40 s | 几何超时 1、带滑脱标记的超时 1 |
| **总体** | **98.04%** | **26/30** | **70.32%–94.69%** | **12.85 s** | **4** |

四个未完成回合均终止于航点超时：羊角锤种子 `128105024`、橡皮种子 `128101003` 无掉手标记；羊角锤种子 `128105027`、橡皮种子 `128101024` 记录有滑脱标记。30 个复测种子已与服务器两批原始日志逐条对应。三项 30 回合（[stage1_formal_30_rollouts.csv](evaluation/manifests/stage1_formal_30_rollouts.csv)） · 原始日志来源（[source_receipts.json](evaluation/raw_logs/source_receipts.json)）

### 视觉展示与可复现索引

#### 1. 六类代表性成功回合 GIF

<p>
  <img src="assets/gifs/09_claw_hammer_swing_down.gif" alt="羊角锤下挥" width="31%">
  <img src="assets/gifs/14_sharpie_marker_write_c.gif" alt="马克笔写 C" width="31%">
  <img src="assets/gifs/08_handle_eraser_wipe_smile.gif" alt="带柄橡皮擦笑脸" width="31%">
</p>

<p>
  <img src="assets/gifs/21_flat_spatula_flip_over.gif" alt="平铲翻转" width="31%">
  <img src="assets/gifs/03_red_brush_sweep_forward.gif" alt="红刷前扫" width="31%">
  <img src="assets/gifs/18_long_screwdriver_spin_vertical.gif" alt="长螺丝刀竖直旋转" width="31%">
</p>

近景沿用正前方 32° 俯视，聚焦操作手和左侧台面。静止臂保留在场景中，外侧部分位于画幅之外。六段 GIF 均从同一几何评估口径下的成功回合全程导出。

`V/` 指外部服务器归档 `/home/ubuntu/eval_isolated/traj24_tracking_success_videos_20261208/`。回合号从 0 开始，帧号从 1 开始。包内入口、服务器原件、哈希和种子对应关系见[媒体索引](docs/media_reproduction_manifest.json)和[复现说明](docs/media_reproduction.md)。

| 工具 / 任务 | 展示文件 | 来源视频 / 回合 / 帧 | 种子 | 评估配置 | 原始日志与真值 | 导出 |
|---|---|---|---:|---|---|---|
| 羊角锤下挥 | [GIF](assets/gifs/09_claw_hammer_swing_down.gif) | `V/videos/09_claw_hammer_swing_down.mp4`，回合 9，源帧 1–439，控制帧 1–877 | `120872959` | [resolved_config.yaml](evaluation/raw_logs/initial_formal/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/initial_formal/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/initial_formal/truth_trace.npz) | [15 fps 导出](docs/media_reproduction.md#gif-导出) |
| 马克笔写 C | [GIF](assets/gifs/14_sharpie_marker_write_c.gif) | `V/videos/14_sharpie_marker_write_c.mp4`，回合 28，源帧 1–205，控制帧 1–410 | `120872978` | [resolved_config.yaml](evaluation/raw_logs/initial_formal/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/initial_formal/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/initial_formal/truth_trace.npz) | [15 fps 导出](docs/media_reproduction.md#gif-导出) |
| 带柄橡皮擦笑脸 | [GIF](assets/gifs/08_handle_eraser_wipe_smile.gif) | `V/videos/08_handle_eraser_wipe_smile.mp4`，回合 92，源帧 1–372，控制帧 1–743 | `128103092` | [resolved_config.yaml](evaluation/raw_logs/screen_0/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/screen_0/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/screen_0/truth_trace.npz) | [15 fps 导出](docs/media_reproduction.md#gif-导出) |
| 平铲翻转 | [GIF](assets/gifs/21_flat_spatula_flip_over.gif) | `V/videos/21_flat_spatula_flip_over.mp4`，回合 86，源帧 1–389，控制帧 1–777 | `128104086` | [resolved_config.yaml](evaluation/raw_logs/screen_1/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/screen_1/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/screen_1/truth_trace.npz) | [15 fps 导出](docs/media_reproduction.md#gif-导出) |
| 红刷前扫 | [GIF](assets/gifs/03_red_brush_sweep_forward.gif) | `V/videos/03_red_brush_sweep_forward.mp4`，回合 61，源帧 1–526，控制帧 1–1052 | `128103061` | [resolved_config.yaml](evaluation/raw_logs/screen_0/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/screen_0/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/screen_0/truth_trace.npz) | [15 fps 导出](docs/media_reproduction.md#gif-导出) |
| 长螺丝刀竖直旋转 | [GIF](assets/gifs/18_long_screwdriver_spin_vertical.gif) | `V/videos/18_long_screwdriver_spin_vertical.mp4`，回合 14，源帧 1–1285，控制帧 1–2570 | `128101014` | [resolved_config.yaml](evaluation/raw_logs/selection_formal/resolved_config.yaml) | [rollouts.jsonl](evaluation/raw_logs/selection_formal/rollouts.jsonl) · [truth_trace.npz](evaluation/raw_logs/selection_formal/truth_trace.npz) | [12 fps 导出](docs/media_reproduction.md#gif-导出) |

#### 2. 大幅手内重定向视频

<p align="center">
  <img src="assets/gifs/marker_120873963_inhand_reorientation_closeup.gif" alt="马克笔手内重定向近景" width="640">
</p>

- **现有重定向素材**　[马克笔重定向近景复现入口](docs/media_reproduction.md#马克笔重定向视频复现)，1600×1200、30 fps、0.5×、6.50 秒。
- **对应回合**　`sharpie_marker/custom_reorient_90deg`，种子 `120873963`，回合 13，完整保存控制帧 1–195。第 131–191 帧对应成片 4.33–6.33 秒，工具相对掌心转动 77.00°、平移 1.33 cm，TCP 最大位移 2.25 cm。
- **原始证据**　[马克笔专项批次](evaluation/raw_logs/marker_inhand/) 包含 `rollouts.jsonl`、`truth_trace.npz`、`render_states.npz` 与 `inhand_state_initnoise_0p01.npz`。另见[手内专项种子](evaluation/manifests/smoke_and_inhand_seeds.csv)及[运动学记录](evaluation/summary/inhand_summary.json)。
- **复现**　按[马克笔视频复现](docs/media_reproduction.md#马克笔重定向视频复现)从已存关节、工具和目标状态逐帧渲染。评估配置见[专项 YAML](evaluation/raw_logs/marker_inhand/resolved_config.yaml)。

## 第二部分 飞书第一阶段专项交付对照

**服务器归档位置** `B/` 指 `/home/ubuntu/eval_isolated/stage1_six_tool_selection_initnoise_0p01_20261208/71950_initnoise_0p01/`，`C/` 指 `/home/ubuntu/eval_isolated/stage1_part1_71950_initnoise_0p01_20261208/`。

| 序号 | 交付要求 | 仓库、归档或服务器位置 | 材料说明 |
|---:|---|---|---|
| 1 | 从干净环境开始安装、编译、下载资产、训练和评估的完整命令 | 基线复现说明（[REPRODUCE.md](REPRODUCE.md)）、依赖（[requirements.txt](environment/requirements.txt)）、`B/launch_initnoise_0p01.py` | 包含 SDK 安装、Release 权重下载、编译依赖、训练与历史评估命令，以及本轮 `initnoise_0p01` 评估启动脚本。 |
| 2 | 各任务启动入口、策略权重名称和默认随机种子 | 基线入口（[reproduce.sh](scripts/reproduce.sh)）、权重清单（[checkpoint.json](checkpoints/checkpoint.json)）、批次及种子（[evaluation_batches.csv](evaluation/manifests/evaluation_batches.csv)） | 权重文件为 `ar5_o30_epoch_071950_rank0.pth`，训练种子为 `0`，选品批次种子为 `20261207`，观测噪声批次种子为 `20361207`，三任务另有逐回合独立种子清单。 |
| 3 | 全部评估种子清单 | 第 71,950 轮筛选与复测种子（[epoch71950_selection_and_retest_seeds.csv](evaluation/manifests/epoch71950_selection_and_retest_seeds.csv)）、冒烟与手内试验种子（[smoke_and_inhand_seeds.csv](evaluation/manifests/smoke_and_inhand_seeds.csv)）、入选三项 30 回合（[stage1_formal_30_rollouts.csv](evaluation/manifests/stage1_formal_30_rollouts.csv)） | 筛选 240 回合与独立复测 60 回合均保留逐回合种子，冒烟与手内试验独立存储，入选 30 回合为独立复测子集。 |
| 4 | 每个任务的配置文件或 manifest | 12 组合资产注册表（[stage1_asset_registry.csv](evaluation/manifests/stage1_asset_registry.csv)）、评估 YAML（[selection_formal_0_30_resolved.yaml](configs/selection_formal_0_30_resolved.yaml)）、`B/batch_confirm_old_0_30_initnoise_0p01/` 与 `B/batch_formal_0_30_initnoise_0p01/` 内的 `cases.json`、`protocol.json`、`resolved_config.yaml` | 完整记录对象、轨迹、文件哈希、配准起点与批次运行参数。 |
| 5 | 未经删减的原始逐回合日志 | 六类筛选批次 [initial_formal](evaluation/raw_logs/initial_formal/)、[screen_0](evaluation/raw_logs/screen_0/)、[screen_1](evaluation/raw_logs/screen_1/)；独立复测批次 [confirm_old](evaluation/raw_logs/confirm_old/)、[selection_formal](evaluation/raw_logs/selection_formal/) | 筛选三批共 240 回合，复测两批共 60 回合；入选三项的 30 回合已与原始 `rollouts.jsonl` 逐条配对，筛选及复测真值见[逐文件路径、字节数与 SHA-256](evaluation/raw_logs/trace_receipts.json)；原始来源见 [source_receipts.json](evaluation/raw_logs/source_receipts.json)。 |
| 6 | 成功率、Task Progress、完成时间、失败类型与置信区间汇总 | 三项 30 回合表（[stage1_formal_30_rollouts.csv](evaluation/manifests/stage1_formal_30_rollouts.csv)）、本页「1.50 cm 评估与六类工具结果」 | 已按 `1.50 cm` 几何口径汇总整轨完成率、平均进度、平均完成用时、失败类型与 95% Wilson 置信区间。 |
| 7 | 失败案例清单，保留失败回合 | 三项 30 回合表（[stage1_formal_30_rollouts.csv](evaluation/manifests/stage1_formal_30_rollouts.csv)）、本页四个未完成种子及第 5 项原始 JSONL | 完整保留全部 4 个未完成回合（2 个无掉手标记几何超时、2 个带滑脱标记超时）及其种子与终止原因。 |
| 8 | 自选三类、每类两个对象和两种任务，共 12 个可启动组合的资产注册表 | 12 组合资产注册表（[stage1_asset_registry.csv](evaluation/manifests/stage1_asset_registry.csv)） | 覆盖锤子、马克笔、橡皮各 4 个对象–轨迹组合，包含资产路径、轨迹路径及对应哈希。 |
| 9 | 自选三类各一个代表对象和轨迹，共 3 条正式验收任务 | 本页任务表、训练与选品范围（[stage1_training_scope.json](evaluation/manifests/stage1_training_scope.json)）、`B/part1_02_formal3_tasks_initnoise_0p01.json` | 锁定羊角锤向下挥动（`claw_hammer/swing_down`）、马克笔写 C（`sharpie_marker/write_c`）、带柄橡皮擦笑脸（`handle_eraser/wipe_smile`）。 |
| 10 | 每条正式任务至少 10 次独立评估的原始数据与汇总 | 三任务 30 回合（[stage1_formal_30_rollouts.csv](evaluation/manifests/stage1_formal_30_rollouts.csv)）及第 5 项原始日志 | 每条任务包含 10 个独立未使用种子，汇总指标与逐回合原始日志均可逐条追溯。 |
| 11 | 同一通用策略最终 checkpoint，以及测试对象与轨迹未用于训练的证明清单 | 权重锁定与 SHA-256（[checkpoint.json](checkpoints/checkpoint.json)）、训练与选品范围（[stage1_training_scope.json](evaluation/manifests/stage1_training_scope.json)）、任务与资产注册（[stage1_asset_registry.csv](evaluation/manifests/stage1_asset_registry.csv)）、程序化训练资产清单（[procedural_asset_manifest.json](evaluation/manifests/procedural_asset_manifest.json)） | 三项任务共用同一第 71,950 轮权重；训练资产清单与测试对象、注册轨迹独立留存，可核验训练阶段使用程序化工具与在线目标。 |
| 12 | 至少两个工具类别各 10 次手内专项，记录掌内平移、转角、手指关节参与和 TCP 位移 | 手内几何证据（[inhand_summary.json](evaluation/summary/inhand_summary.json)）、手内种子（[smoke_and_inhand_seeds.csv](evaluation/manifests/smoke_and_inhand_seeds.csv)）、[包内手内专项状态](evaluation/raw_logs/marker_inhand/inhand_state_initnoise_0p01.npz)与 `B/batch_inhand_0_40_initnoise_0p01/inhand_state_initnoise_0p01.npz` 服务器补充归档 | 锤子和马克笔各有 10 次手内专项记录，包含工具相对手掌平移、转角、参与手指关节及 TCP 位移运动学数据。 |
| 13 | 至少一项 45° 或 3 cm 大幅手内重定向的完整日志及双视角视频 | 手内几何记录（[inhand_summary.json](evaluation/summary/inhand_summary.json)）、[全景与近景复现索引](docs/media_reproduction.md#马克笔重定向视频复现)、[专项真值](evaluation/raw_logs/marker_inhand/truth_trace.npz) | 马克笔种子 `120873963` 的第 131–191 帧记录到相对转角 `77.00°`、TCP 最大位移 `2.25 cm`，并有同种子的全景及近景素材。 |
| 14 | 各任务成功率、平均 Task Progress、完整轨迹率与失败原因统计 | 本页三项结果表、逐回合结果（[stage1_formal_30_rollouts.csv](evaluation/manifests/stage1_formal_30_rollouts.csv)）、[首次掉手重评](evaluation/summary/drop_reassessment/reassessment.md) | 三任务已给出 `1.50 cm` 几何口径下的整轨率、平均进度与超时/滑脱失败统计。六类首次掉手统计见重评报告。 |
| 15 | 12 个 DexToolBench 组合的启动截图或自动冒烟日志 | 120 条自动冒烟记录（[stage1_smoke_120.csv](evaluation/manifests/stage1_smoke_120.csv)）、`C/part1_08_smoke_12pairs_initnoise_0p01.log` 与 `B/part1_08_smoke_12pairs_initnoise_0p01.log` | 12 个组合每组 10 次、共 120 条启动冒烟记录，全部为 `PASS` 并在独立日志中留存。 |

[环境安装与运行](REPRODUCE.md) · [权重与校验](checkpoints/SHA256SUMS) · [评估总表](evaluation/summary/results.csv) · [失败明细](evaluation/summary/failures.csv)
