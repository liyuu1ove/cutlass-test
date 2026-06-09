#!/bin/bash

#YBATCH -r a100_1
#SBATCH --time=00:05:00
#SBATCH --output=outputs/%j.out
#SBATCH --error=error/%j.err

module load cuda/12.8

make run

