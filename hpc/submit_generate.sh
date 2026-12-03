#!/bin/bash
#SBATCH --job-name=gen_phase2
#SBATCH --output=gen_phase2_%j.log
#SBATCH --time=00:30:00
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4

# Load environment
cd $SCRATCH/project_compass
source compass_env/bin/activate
export PYSM_LOCAL_DATA=$SCRATCH/pysm-data

# Run dataset generation
python generate_dataset.py
