#!/bin/bash
#SBATCH --job-name=train_phase2
#SBATCH --output=train_phase2_%j.log
#SBATCH --time=02:00:00
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4

# Load environment
cd $SCRATCH/project_compass
source compass_env/bin/activate

# Run Phase 2 Training
python train.py
