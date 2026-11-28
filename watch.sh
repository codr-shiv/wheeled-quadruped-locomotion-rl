#!/usr/bin/env bash
# Watch a policy in Terrain.py on the OFFICIAL leg curve.
#   ./watch.sh                 current best (Stage 2 result), gamma 1
#   ./watch.sh flat            current best, gamma 0 (flat, no randomisation)
#   ./watch.sh s1              Stage 1 result
#   ./watch.sh s4              Stage 4 speed checkpoint (v4 iteration 400, clamp 6.5 m/s)
#   ./watch.sh <file.pt> [g]   any exported final.pt, gamma g (default 1.0)
cd /home/team8914/interiit/xterra_high_speed_challenge
R=/home/team8914/interiit/xterra_high_speed_challenge/outputs/runc
M=$R/best_s2/export/final.pt; G=1.0
case "${1:-}" in
  flat) G=0.0 ;;
  s1) M=$R/best_s1/export/final.pt ;;
  s4) M=$R/mon/s4_v4/400/export/final.pt ;;
  "") ;;
  *) M=$(realpath "$1"); G=${2:-1.0} ;;
esac
echo "model: $M   gamma: $G   (official leg curve)"
exec /home/team8914/miniconda3/envs/dhav/bin/python $R/terrain_view_xt2026.py --model "$M" --gamma "$G"
