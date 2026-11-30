#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=catalytic_test
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mlu@zib.de

#SBATCH -n 1
#SBATCH --mem=8G
#SBATCH --time=02:00:00

## 60 array tasks, each runs N_RUNS independent trajectories
#SBATCH --array=0-59

#SBATCH --output=logs/catalytic_%A_%a.out
#SBATCH --error=logs/catalytic_%A_%a.err

# Usage (D and TAU are passed on the command line):
#   sbatch --export=ALL,D=750,TAU=2e-6 run_catalytic.sh     # case (a)
#   sbatch --export=ALL,D=750,TAU=1e-6 run_catalytic.sh     # case (d)
D=${D:-750}
TAU=${TAU:-2e-6}
N_RUNS=${N_RUNS:-2}

# --- Environment ---
source ~/bistable_model_simulation_hetero_kappas/schloegl_env/bin/activate

# --- Run ---
cd ~/bistable_model_simulation_hetero_kappas
mkdir -p logs

echo "Task ${SLURM_ARRAY_TASK_ID}: D=${D}, tau=${TAU}, n_runs=${N_RUNS}, starting on $(hostname) at $(date)"

srun python3 -m scripts.runners.catalytic_test --D ${D} --tau ${TAU} --n_runs ${N_RUNS}

echo "Task ${SLURM_ARRAY_TASK_ID} finished at $(date)"
