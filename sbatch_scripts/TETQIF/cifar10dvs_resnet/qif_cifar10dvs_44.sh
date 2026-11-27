#!/bin/bash

#SBATCH -N 1            # number of nodes
#SBATCH -c 8           # number of cpus
#SBATCH -G a100:1	# number of GPUS
#SBATCH --mem=32G	# amount of memory
#SBATCH -t 0-08:00:00     # time in d-hh:mm:ss
#SBATCH -p general      # partition
#SBATCH -q public       # QOS
#SBATCH -o ./out/%j.out # file to save job's STDOUT (%j = JobId)
#SBATCH -e ./err/%j.err # file to save job's STDERR (%j = JobId)

#SBATCH --export=NONE   # Purge the job-submitting shell environment

module load mamba/latest

source activate QIF

cd ~/discretized-qif-neuron-model-archive/src

python3 main.py \
    --dataset cifar10dvs \
    --model itqifresnet19 \
    --loss tet \
    --lamb 0.001 \
    --sg asym_rectangle \
    --encoder identity \
    --decode identity \
    --epochs 100 \
    --optimizer adam \
    --lr 1e-3 \
    --l2 5e-4 \
    --scheduler cosine \
    --batch_size 64 \
    --num_workers 8 \
    --name "TET_ITQIFResNet19_Dropout_Cosine_Augmentations_44" \
    --seed 44