#!/bin/bash
#SBATCH --partition=small
#SBATCH --job-name=check_keq
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mlu@zib.de
#SBATCH -n 1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/check_keq_%j.out
#SBATCH --error=logs/check_keq_%j.err

source ~/bistable_model_simulation_hetero_kappas/schloegl_env/bin/activate
cd ~/bistable_model_simulation_hetero_kappas
mkdir -p logs

B=simulation_data/spatial_data/homo_updated_tf_24.0
python3 -m scripts.analysis.check_keq \
  ${B}_750.0_tau_2e-06  ${B}_1500.0_tau_1e-06  ${B}_3000.0_tau_5e-07 \
  ${B}_750.0_tau_1e-06  ${B}_1500.0_tau_5e-07  ${B}_3000.0_tau_2.5e-07
