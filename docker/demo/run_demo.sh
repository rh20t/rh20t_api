#!/bin/bash
# Run all checks on the downloaded sample and print the verdict.
#   RH20T_DATA  folder filled by fetch_data.sh     RH20T_OUT  folder for logs, JSON, screenshot
#   INTERVAL    time step of the clouds and the viewer in ms (default 500, upstream 100)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export RH20T_DATA="${RH20T_DATA:-/data}" RH20T_OUT="${RH20T_OUT:-/out}"
if [ ! -d "$RH20T_DATA/lowdim" ]; then
  echo "[demo] no data in $RH20T_DATA: run docker/demo/fetch_data.sh first"; exit 2
fi
rm -f "$RH20T_OUT"/check_*.json
python "$here/check_data.py" > "$RH20T_OUT/check_data.log" 2>&1 || echo "[demo] check_data.py failed"
# visualize.py imports pynput, which needs an X server even for --preprocess
xvfb-run -a -s "-screen 0 1600x1000x24" bash -c '
  for scene in task_0001_user_0007_scene_0002_cfg_0005 task_0001_user_0014_scene_0001_cfg_0007; do
    cfg="${scene: -1}"
    if [ ! -d "$RH20T_DATA/rgb640/RH20T_cfg$cfg/$scene" ] || [ ! -d "$RH20T_DATA/depth640/RH20T_cfg$cfg/$scene" ]; then
      echo "[demo] no 640x360 RGB or depth for cfg$cfg, C5 skipped"; continue
    fi
    python "$1/check_cloud.py" "$2/$cfg" "$cfg" "$scene" "$3" > "$RH20T_OUT/check_cloud_cfg$cfg.log" 2>&1 \
      || echo "[demo] check_cloud.py failed for cfg$cfg"
  done
  [ -f "$2/7/scene_dir.txt" ] || exit 0
  python "$1/check_view.py" "$2/7" > "$RH20T_OUT/check_view.log" 2>&1 || echo "[demo] check_view.py failed"
' _ "$here" "$work" "${INTERVAL:-500}"
python "$here/summarize.py"
