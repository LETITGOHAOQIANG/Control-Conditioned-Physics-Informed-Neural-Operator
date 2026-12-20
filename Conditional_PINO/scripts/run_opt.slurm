#!/bin/bash
# =============================================================================
#  Step 6a - well-control optimisation with the Conditional PINO, one GPU.
#      sbatch scripts/run_opt.slurm <pso|ga> <name> [options of src.optimization.run_opt]
#  e.g.
#      sbatch scripts/run_opt.slurm pso opt1
#      sbatch scripts/run_opt.slurm ga opt1
#  Run from the Conditional_PINO root (WD=t1 by default: sbatch --export=ALL,WD=t2 ...).
# =============================================================================
#SBATCH --job-name=CPINO_opt
#SBATCH --partition=serc,gpu
#SBATCH --output=runs/logs/opt_%x_%j.out
#SBATCH --error=runs/logs/opt_%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus=1

set -u
WD=${WD:-t1}
ALGO=$1
NAME=$2
shift 2
export PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m src.optimization.run_opt --working_dir "$WD" --algo "$ALGO" --name "$NAME" "$@"
