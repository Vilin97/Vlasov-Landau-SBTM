#!/bin/bash
#SBATCH --job-name=vml_profile_steps
#SBATCH --account=naske
#SBATCH --partition=gpu-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=1:00:00
#SBATCH --output=logs/%x_%A.out
# Full time step (blob, SBTM) in the same environment as profile.slurm.
source /gpfs/projects/mathai/vilin/miniconda3/etc/profile.d/conda.sh
conda activate vlsbtm
for n in 500000 1000000 3000000; do
  python3 experiments/profile_components.py --n $n --gpu 0 --reps 3 --components step_blob step_sbtm --out results/revision/profile_steps_n${n}.json
done
