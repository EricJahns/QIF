#!/bin/bash

#SBATCH -N 1            # number of nodes
#SBATCH -c 36           # number of cpus
#SBATCH -G a100:4	# number of GPUS
#SBATCH --mem=256G	# amount of memory
#SBATCH -t 7-00:00:00     # time in d-hh:mm:ss
#SBATCH -p general      # partition
#SBATCH -q public       # QOS
#SBATCH -o ./out/%j.out # file to save job's STDOUT (%j = JobId)
#SBATCH -e ./err/%j.err # file to save job's STDERR (%j = JobId)
#SBATCH --export=NONE   # Purge the job-submitting shell environment

module load mamba/latest

source activate QIF

export HF_HOME="Add your hugging face home here"

cd ~/discretized-qif-neuron-model-archive/src

python3 main.py \
    --dataset imagenet \
    --model itqifresnet34 \
    --loss tet \
    --lamb 0.001 \
    --sg asym_rectangle \
    --encoder copy \
    --decode identity \
    --epochs 350 \
    --optimizer sgd \
    --lr 0.1 \
    --l2 5e-5 \
    --momentum 0.9 \
    --scheduler cosine \
    --batch_size 128 \
    --seq_length 4 \
    --checkpoint 25 \
    --name "TET_ITQIFResNet34_ImageNet_Cutout_T4" \
    --num_workers 6 \
    --seed 42 \
    --ddp True \
    --warmup True
 
exit