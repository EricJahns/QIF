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
    --dataset cifar100 \
    --model itqifresnet19 \
    --loss tet \
    --lamb 0.05 \
    --sg asym_rectangle \
    --encoder copy \
    --decode identity \
    --epochs 400 \
    --optimizer sgd \
    --lr 0.15 \
    --l2 1e-4 \
    --momentum 0.9 \
    --scheduler cosine \
    --batch_size 128 \
    --seq_length 2 \
    --checkpoint 50 \
    --name "TET_ITQIFResNet19_CIFAR100_AutoAugment_T2_42" \
    --num_workers 6 \
    --seed 42