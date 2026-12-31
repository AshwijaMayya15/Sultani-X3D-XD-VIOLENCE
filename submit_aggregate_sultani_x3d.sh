#!/bin/bash
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <config_name> [gpu_name] [--after <jobid>]"; exit 1; }
CONFIG_NAME="$1"; GPU_NAME="${2:-h100}"
RUNDIR="$HOME/SULTANIX3DXD/runs/sultani_x3d_${CONFIG_NAME}"
DEP=()
if [ "${3:-}" == "--after" ] && [ -n "${4:-}" ]; then DEP=(--dependency="afterok:$4"); fi
sbatch --job-name="sultani_x3d_agg_${CONFIG_NAME}" \
  --export=ALL,CONFIG_NAME="$CONFIG_NAME",RUNDIR="$RUNDIR",GPU_NAME="$GPU_NAME" \
  --output="$RUNDIR/aggregate_%j.out" --error="$RUNDIR/aggregate_%j.err" \
  "${DEP[@]}" aggregate_sultani_x3d.sh