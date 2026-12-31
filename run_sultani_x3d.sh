#!/bin/bash
#SBATCH --job-name=sultani_x3d_seed
#SBATCH --partition=h100
#SBATCH --qos=mtech
#SBATCH --gres=gpu:ugpg_3g47gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-14
# Launch via ./submit_sultani_x3d.sh <config_name>   (LR env var optional, default 0.001)
SEED=$SLURM_ARRAY_TASK_ID
LR="${LR:-0.001}"
echo "config=$CONFIG_NAME rundir=$RUNDIR seed=$SEED lr=$LR node=$(hostname) $(date)"
source /home/shared/miniconda/etc/profile.d/conda.sh
conda activate stride
cd "$HOME/SULTANIX3DXD"
python train_xd.py --cache_dir cache_sultani --out_dir "$RUNDIR/models" --seed "$SEED" --lr "$LR"
python eval_xd.py --cache_dir cache_sultani --model_file "$RUNDIR/models/xd_sultani_${SEED}.pkl" \
  --out_dir "$RUNDIR/eval_results" --seed "$SEED"
echo "seed $SEED done $(date)"