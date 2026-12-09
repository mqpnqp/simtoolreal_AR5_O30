#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: bash export_gif.sh FFMPEG SOURCE_MP4 OUTPUT_GIF FPS" >&2
  exit 2
fi

ffmpeg=$1
source=$2
output=$3
fps=$4

"$ffmpeg" -nostdin -hide_banner -loglevel error -n -threads 1 -i "$source" \
  -filter_complex_threads 1 \
  -filter_complex "[0:v]crop=720:540:332:370,scale=640:480:flags=lanczos,fps=$fps,split[v][palettein];[palettein]palettegen=max_colors=128:stats_mode=full[palette];[v][palette]paletteuse=dither=none:diff_mode=rectangle" \
  -an -loop 0 "$output"
