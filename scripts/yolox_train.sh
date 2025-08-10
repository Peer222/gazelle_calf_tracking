#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -J yolox
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH -o results/yolox/slurm/%j.out
#SBATCH --partition=ai
#SBATCH --time=24:00:00


module load Miniconda3
#source "/${home}/.bashrc"

conda activate ml_bytetrack

cd /bigwork/nhwpduep/ml_project

if [ -z "$1" ]
  then
    echo "No config file supplied"
fi

export WANDB_MODE="offline"
python yolox_train.py -f "$1" --fp16 --logger wandb wandb-entity peer222-luh wandb-project ml_gazelle_project
