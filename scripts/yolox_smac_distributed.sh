#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH -J yolox_smac
#SBATCH --mem=32G
#SBATCH -o slurm_outputs/yolox_smac-%j.out
#SBATCH --partition=ai
#SBATCH --time=48:00:00

module load Miniconda3
#source "/${home}/.bashrc"

conda activate ml_yolox_smac

cd /bigwork/nhwpduep/ml_project

python yolox_smac.py --distributed --num-workers 3
