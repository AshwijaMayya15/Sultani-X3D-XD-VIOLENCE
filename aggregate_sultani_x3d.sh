#!/bin/bash
#SBATCH --job-name=sultani_x3d_aggregate
#SBATCH --partition=h100
#SBATCH --qos=mtech
#SBATCH --gres=gpu:ugpg_3g47gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
# Launch via ./submit_aggregate_sultani_x3d.sh <config_name> [gpu_name] [--after <jobid>]
# aggregate_results.py / full_report.py = the same fixed copies used for the other baselines.
echo "config=$CONFIG_NAME rundir=$RUNDIR gpu_name=$GPU_NAME job=$SLURM_JOB_ID node=$(hostname) $(date)"
source /home/shared/miniconda/etc/profile.d/conda.sh
conda activate stride
cd "$HOME/SULTANIX3DXD"

N=$(ls "$RUNDIR"/eval_results/seed_*.json 2>/dev/null | wc -l)
echo "found $N seed result files"
[ "$N" -lt 15 ] && echo "WARNING: expected 15, found $N"

python aggregate_results.py --in_dir "$RUNDIR/eval_results/" --config_name "$CONFIG_NAME" \
  --out_md "$RUNDIR/eval_results/summary.md" --out_csv "$RUNDIR/eval_results/summary.csv"

CKPT="$RUNDIR/models/xd_sultani_0.pkl"
if [ -f "$CKPT" ]; then
  python profile_learner.py --in_features 192 --model "$CKPT" --gpu_name "${GPU_NAME:-h100}" --out "$RUNDIR/eval_results/efficiency.json"
else
  echo "WARNING: $CKPT missing -- skipping efficiency"
fi

python full_report.py --eval_dir "$RUNDIR/eval_results/" --config_name "$CONFIG_NAME" \
  --efficiency_json "$RUNDIR/eval_results/efficiency.json" \
  --out_md "$RUNDIR/eval_results/full_report.md"
echo "aggregate finished: $(date)"