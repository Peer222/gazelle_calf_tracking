#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -J yolox
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH -o slurm_outputs/yolox-%j.out
#SBATCH --partition=ai
#SBATCH --time=24:00:00


module load Miniconda3
#source "/${home}/.bashrc"

conda activate ml_bytetrack

cd /bigwork/nhwpduep/ml_project

nvidia-smi

python yolox_train.py -f config/yolox/gazelle_yolox_m_sc.py -b 16 --fp16
