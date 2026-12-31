#!/bin/bash
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: $0 <config_name> [lr]"; exit 1; }
CONFIG_NAME="$1"; LR="${2:-0.001}"
PROJECT="$HOME/SULTANIX3DXD"
RUNDIR="$PROJECT/runs/sultani_x3d_${CONFIG_NAME}"
mkdir -p "$RUNDIR"/{models,eval_results}
JOBID=$(sbatch --parsable --job-name="sultani_x3d_${CONFIG_NAME}" \
  --export=ALL,CONFIG_NAME="$CONFIG_NAME",RUNDIR="$RUNDIR",LR="$LR" \
  --output="$RUNDIR/sultani_%A_%a.out" --error="$RUNDIR/sultani_%A_%a.err" run_sultani_x3d.sh)
echo "Submitted $JOBID -> $RUNDIR (lr=$LR)"