<!-- PROJECT LOGO -->
<br />
<div align="center">
    <img src="https://www.ai.uni-hannover.de/typo3temp/focuscrop/e8a88c32efe940d6f6c2dbc8d64e3c6f49314de8-fp-16-9-0-0.jpg" alt="Logo" width="250px"/>
    <h1 align="center">AutoML Improved Gazelle Calf Tracking</h1>
</div>

## About the Project
This is the repository of my ML Project at Leibniz University Hanover in cooperation with the Zoo Hannover about the tracking of gazelle calfs.
Therefore, a new challenging object detection dataset is created. This dataset is first used to train the popular as a baseline. Second, multi-fidelity hyperparameter optimization is performed with SMAC to further improve the prediction results of the baseline model. The baseline and the optimized version achieve a COCOAP50 test score of 45.9% and 48.8%, respectively.
<div align="center">
    <img src="./assets/gazelle_photo.jpg" alt="Photo of a Gazelle" width="500"/>
</div>



## Getting Started

### Installation
Your system should have an available cuda GPU. All scripts and configs work with a SLURM compute cluster but should be adaptable to other systems.  
Clone the repository: 
```shell
git clone https://github.com/LUH-AI/ML-Project-Duensing
cd ML-Project-Duensing
```  

### Conda
Setup a conda environment:  
```shell
conda create -n look_a_gazelle python=3.8
conda activate look_a_gazelle
pip install -r requirements.txt
```

### Data
Download the dataset:  

Download frames and annotations from ...TODO.  

## Usage  

1. Train a YOLOX model configuration by executing 
```shell
sbatch scripts/yolox_train.sh config/yolox/your_experiment_file.py
```  
Insert a given experiment file from `config/yolox/` or create a new one.  
You have to log in your wandb account (run `wandb login`) and change the script accordingly or remove wandb related arguments.  

2. Evaluate a YOLOX model by executing
```shell
srun -G 1 --mem 16G python yolox_evaluate.py --exp-file [path/to/your/exp_file.py] --checkpoint [path/to/your/checkpoint.pth] --dataset [test/val]
```
3. Analyse a video by running 
```shell
srun -G 1 --mem 16G python yolox_inference.py video --save_result --fp16 --device gpu -f [your_exp_file.py] -c [your_model_checkpoint] --path [path/to/your/video.mp4]
```  
4. Run a smac multi-fidelity hyperparameter optimization experiment by executing 
```shell
sbatch scripts/yolox_sweeper.sh
```  
It uses the configurations from config/hpo.
