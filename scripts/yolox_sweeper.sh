#!/bin/bash
#SBATCH -J yolox_sweeper
#SBATCH -o results/sweep/slurm/%j-main_log.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=12G
#SBATCH --partition=ai
#SBATCH --time=4-00:00:00
#SBATCH --get-user-env

module load Miniconda3
#source "/${home}/.bashrc"

conda activate ml_yolox_sweeper

cd /bigwork/nhwpduep/ml_project

TIMESTAMP="$(date -d @$EPOCHSECONDS --rfc-3339=seconds)"
echo "$TIMESTAMP"

python utils/get_n_trials.py --timestamp "$TIMESTAMP"
N_TRIALS=`cat "results/sweep/${TIMESTAMP}/n_trials"`
echo "$N_TRIALS"

python -m yolox_sweeper --multirun timestamp="$TIMESTAMP" hydra.sweeper.n_trials="$N_TRIALS"
