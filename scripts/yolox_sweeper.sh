#!/bin/bash
#SBATCH -J yolox_sweeper
#SBATCH -o results/sweep/launcher/main/%j-main_log.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=24G
#SBATCH --partition=ai
#SBATCH --time=3-00:00:00
#SBATCH --get-user-env

module load Miniconda3
#source "/${home}/.bashrc"

conda activate ml_yolox_sweeper

cd /bigwork/nhwpduep/ml_project

python -m yolox_sweeper --multirun
