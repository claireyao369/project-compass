#!/bin/bash
#SBATCH --job-name=compass_datagen
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=datagen_%j.out
#SBATCH --error=datagen_%j.err

module load StdEnv/2023 python/3.11.5 cuda/12.2
source $SCRATCH/project_compass/compass_env/bin/activate

python $SCRATCH/project_compass/generate_training_data.py
