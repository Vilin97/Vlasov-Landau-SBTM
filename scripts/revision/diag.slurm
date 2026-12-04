#!/bin/bash
#SBATCH --job-name=vml_diag
#SBATCH --account=naske
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-3
# Two-stream (nu = 0.24, n = 10^6) SBTM runs that vary one numerical parameter each,
# to locate the late-time discrepancy with the Eulerian reference.
NAMES=(dt0.025 K300 B1e5 M200)
ARGS=("--dt 0.025" "--dt 0.05 --sbtm_num_batch_steps 300" "--dt 0.05 --sbtm_batch_size 100000" "--dt 0.05 --M 200")
M_DEFAULT=100
i=$SLURM_ARRAY_TASK_ID
source /gpfs/projects/mathai/vilin/miniconda3/etc/profile.d/conda.sh
conda activate vlsbtm
export WANDB_MODE=offline
mkdir -p results/revision
EXTRA=${ARGS[$i]}
case "$EXTRA" in *"--M "*) MARG="";; *) MARG="--M $M_DEFAULT";; esac
# history is read afterwards from wandb/offline-run-* with scripts/revision/read_offline.py
python3 experiments/vlasov-landau-two-stream.py \
  --n 1000000 $MARG --dv 3 --C 0.24 --score_method sbtm --gpu 0 \
  --wandb_mode offline --wandb_project vml_revision --wandb_run_name ts_sbtm_${NAMES[$i]} $EXTRA
