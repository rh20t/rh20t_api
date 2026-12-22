#!/bin/bash
# Download the sample used by the demo into $RH20T_DATA. No account is needed.
#   default               Cfg 3 5 7 (UR5, Franka, KUKA), about 1.7 GB of transfer
#   CFGS="1 2 3 4 5 6 7"  all configurations, about 4 GB of transfer
set -e
here="$(dirname "$0")"
data="${RH20T_DATA:-/data}"
for cfg in ${CFGS:-3 5 7}; do
  python3 "$here/fetch_sample.py" calib "$cfg" 1000 "$data"
  python3 "$here/fetch_sample.py" lowdim "$cfg" 60 "$data"
  python3 "$here/fetch_sample.py" color "$cfg" 40 "$data"
done
# RGB and depth video of the 640x360 release, for the point cloud and the viewer.
# Google Drive often reports "quota exceeded" for these files; the other checks do not need them.
for cfg in 5 7; do
  for source in rgb640 depth640; do
    python3 "$here/fetch_sample.py" "$source" "$cfg" 220 "$data" \
      || echo "[fetch] no $source for cfg$cfg: try again later (often within 24 h); C5 needs it, and C6 for cfg7"
  done
done
