#!/bin/bash
#SBATCH --job-name=compass_train
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --gpus-per-node=1

cd $SCRATCH/project_compass
source compass_env/bin/activate

python -u train.py
