#!/bin/bash
#SBATCH --job-name=vml_profile
#SBATCH --account=naske
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%A.out
# Per-component time and peak GPU memory of one time step (two-stream setup, d_v = 3).
source /gpfs/projects/mathai/vilin/miniconda3/etc/profile.d/conda.sh
conda activate vlsbtm
mkdir -p results/revision
nvidia-smi --query-gpu=name,memory.total --format=csv
for n in 500000 1000000 3000000; do
  python3 experiments/profile_components.py --n $n --gpu 0 --reps 5 --out results/revision/profile_n${n}.json
done
