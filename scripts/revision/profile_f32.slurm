#!/bin/bash
#SBATCH --job-name=vml_profile_f32
#SBATCH --account=naske
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%A.out
# Collision force with the score in float64 vs float32 (network output dtype).
source /gpfs/projects/mathai/vilin/miniconda3/etc/profile.d/conda.sh
conda activate vlsbtm
for n in 500000 1000000 3000000; do
  python3 experiments/profile_components.py --n $n --gpu 0 --reps 3 --components collision collision_f32score --out results/revision/profile_f32_n${n}.json
done
