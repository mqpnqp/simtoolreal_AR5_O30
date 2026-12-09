# 视觉素材复现

本页对应第 71,950 轮权重的六段几何成功回合及马克笔手内重定向。逐项的回合号、种子、源视频与日志路径、配置路径和哈希见 [媒体索引](media_reproduction_manifest.json)。

## 找到原始数据

- [包内原始评估批次](../evaluation/raw_logs/) 与[逐文件收据](../evaluation/raw_logs/trace_receipts.json)对应。六个 GIF 使用 [initial_formal](../evaluation/raw_logs/initial_formal/)、[screen_0](../evaluation/raw_logs/screen_0/)、[screen_1](../evaluation/raw_logs/screen_1/) 及 [selection_formal](../evaluation/raw_logs/selection_formal/)。
- 外部服务器源片归档位于 `/home/ubuntu/eval_isolated/traj24_tracking_success_videos_20261208/`。其中 `tracking_success_index.csv` 有 **23 条**候选，**19 条**有独立核验记录，入选的 **6 个 GIF** 均在这 19 条内。[候选、复核与入选索引](media_reproduction_manifest.json)
- 从包内的[马克笔专项批次](../evaluation/raw_logs/marker_inhand/)读取原始状态。原始日志、种子与运动学记录见[来源收据](../evaluation/raw_logs/source_receipts.json)、[专项种子](../evaluation/manifests/smoke_and_inhand_seeds.csv)及[手内摘要](../evaluation/summary/inhand_summary.json)。各批次外部服务器路径与文件哈希记录在[媒体索引](media_reproduction_manifest.json)。
- 回合号为从 0 开始的环境索引，控制帧区间从 1 开始，包含首尾帧。几何成功采用单控制步最大关键点误差 ≤1.50 cm。

## GIF 导出

以下 Bash 命令从解压后的 `stage1_submission/` 根目录运行。`SOURCE_VIDEOS` 指向服务器源片归档的 `videos/`，也可以设为按媒体索引校验后的源片副本目录。

```bash
SOURCE_VIDEOS=/home/ubuntu/eval_isolated/traj24_tracking_success_videos_20261208/videos
FFMPEG=ffmpeg
GIF_OUT=$(mktemp -d)

for clip in \
  09_claw_hammer_swing_down \
  14_sharpie_marker_write_c \
  08_handle_eraser_wipe_smile \
  21_flat_spatula_flip_over \
  03_red_brush_sweep_forward \
  18_long_screwdriver_spin_vertical; do
  fps=15
  if [[ "$clip" == 18_* ]]; then fps=12; fi
  bash scripts/export_gif.sh "$FFMPEG" \
    "$SOURCE_VIDEOS/$clip.mp4" "$GIF_OUT/$clip.gif" "$fps"
done
```

脚本使用完整 MP4 时间轴，从原 1600×1200 画面以左上角 `(332, 370)` 裁出 `720×540`，输出 `640×480` 循环 GIF。所有素材采用同一 4:3 近景取景，螺丝刀按 12 fps 导出，其余为 15 fps。镜头保留正前方 32° 俯视，静止臂靠近台面的一段仍在画面内。

## 马克笔重定向视频复现

以下 Bash 命令从解压后的 `stage1_submission/` 根目录运行，使用原 Ubuntu 服务器的共享运行时。[捕获清单](../evaluation/raw_logs/marker_inhand/capture_manifest.json)记录实际 URDF、网格与关节顺序。现有全景和近景渲染的文件名、体积与 SHA-256 见[媒体索引](media_reproduction_manifest.json)，此处提供近景重渲染入口。本次运行使用服务器的 CPU Mesa EGL / llvmpipe，以及原渲染脚本中列出的两个渲染依赖目录。迁移到其他机器时需提供同一套模型和渲染依赖，并让清单中的资产路径在该机器可解析。

```bash
BATCH="$PWD/evaluation/raw_logs/marker_inhand"
BIN=/home/ubuntu/eval_isolated/simtoolreal_ar5_o30_stress_test_1p5cm_20261207/stress_test/runtime/conda/bin
WORK=$(mktemp -d)

"$BIN/python" scripts/prepare_inhand.py "$BATCH" "$WORK"
cp scripts/studio.py "$WORK/scripts/studio.py"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  nice -n 12 "$BIN/python" "$WORK/scripts/studio.py" 1
"$BIN/ffprobe" -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration \
  -of json "$WORK/videos/marker_120873963_inhand_reorientation_closeup.mp4"
```

脚本逐帧读取种子 `120873963` 的全部 195 个关节、工具和目标位姿样本。近景通过投影窗口以原生 `1600×1200` 渲染，静止臂的模型保留在场景里。60 Hz 轨迹逐样本渲染并以 30 fps 编码，所以实际播放为 0.5×、总时长 6.50 秒。真值第 131–191 帧对应成片 4.33–6.33 秒，窗口末端相对转角 77.00°、相对掌心平移 1.33 cm，窗口内 TCP 最大位移 2.25 cm。
