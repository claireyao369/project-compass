#!/bin/bash
#SBATCH --job-name=gen_phase3
#SBATCH --output=gen_phase3_%j.log
#SBATCH --error=gen_phase3_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8

module load python
source $SCRATCH/project_compass/compass_env/bin/activate

python generate_phase3_dataset.py
