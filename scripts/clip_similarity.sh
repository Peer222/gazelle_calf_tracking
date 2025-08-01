#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -J clip_sim
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH -o slurm_outputs/clip_sim-%j.out
#SBATCH --partition=tnt,ai
#SBATCH --time=24:00:00


module load Miniconda3
#source "/${home}/.bashrc"

conda activate ml_clip

cd /bigwork/nhwpduep/ml_project

python zero_shot_clip.py --prompt "a photo of a gazelle calf drinking from its mother" --dataset-split train
