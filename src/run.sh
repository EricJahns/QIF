#!/bin/bash

##############################################
# F-MNIST T = 2                             #
##############################################

# python3 main.py \
#     --dataset fmnist \
#     --model itqiflenet5 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 10 \
#     --optimizer sgd \
#     --lr 0.1 \
#     --l2 1e-4 \
#     --momentum 0.9 \
#     --seq_length 2 \
#     --batch_size 128 \
#     --name "ITQIFLeNet5_T2"

##############################################
# CIFAR-10 T = 2                             #
##############################################

python3 main.py \
    --dataset cifar10 \
    --model itqifresnet19 \
    --loss crossentropy \
    --sg asym_rectangle \
    --encoder copy \
    --decode mean \
    --epochs 400 \
    --optimizer sgd \
    --lr 0.1 \
    --l2 1e-4 \
    --momentum 0.9 \
    --scheduler cosine \
    --batch_size 128 \
    --seq_length 2 \
    --checkpoint 50 \
    --name "ITQIFResNet19_CIFAR10_T2_42" \
    --num_workers 6 \
    --seed 42

# python3 main.py \
#     --dataset cifar10 \
#     --model itlifresnet19 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 350 \
#     --optimizer sgd \
#     --lr 0.1 \
#     --l2 1e-4 \
#     --nesterov True \
#     --momentum 0.9 \
#     --scheduler cosine \
#     --seq_length 2 \
#     --batch_size 128 \
#     --checkpoint 25 \
#     --name "ITLIFResNet19_T2" \
#     --num_workers 6 

##############################################
# CIFAR-10 T = 4                             #
##############################################

# python3 main.py \
#     --dataset cifar10 \
#     --model itqifresnet19 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 350 \
#     --optimizer sgd \
#     --lr 0.1 \
#     --l2 1e-4 \
#     --nesterov True \
#     --momentum 0.9 \
#     --scheduler cosine \
#     --seq_length 4 \
#     --batch_size 128 \
#     --checkpoint 25 \
#     --name "QIFResNet19_T4" \
#     --num_workers 6 \
#     --seed 42

##############################################
# CIFAR-100 T = 2                            #
##############################################

# python3 main.py \
#     --dataset cifar100 \
#     --model itqifresnet19 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 350 \
#     --optimizer sgd \
#     --momentum 0.9 \
#     --lr 0.1 \
#     --l2 5e-4 \
#     --nesterov True \
#     --scheduler cosine \
#     --seq_length 2 \
#     --batch_size 128 \
#     --checkpoint 25 \
#     --num_workers 6 \
#     --name "QIFResNet19_CIFAR100_Cutout_T2" \
#     --seed 42 

# python3 main.py \
#     --dataset cifar100 \
#     --model itlifresnet19 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 350 \
#     --optimizer sgd \
#     --momentum 0.9 \
#     --lr 0.001 \
#     --l2 5e-4 \
#     --nesterov True \
#     --scheduler cosine \
#     --seq_length 2 \
#     --batch_size 128 \
#     --checkpoint 25 \
#     --num_workers 6 \
#     --name "ITLIFResNet19_CIFAR100_AutoAugment_T2" \
#     --seed 42

##############################################
# CIFAR-100 T = 4                            #
##############################################

# python3 main.py \
#     --dataset tinyimagenet \
#     --model itqifresnet34 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 5 \
#     --optimizer sgd \
#     --momentum 0.9 \
#     --lr 0.1 \
#     --l2 1e-4 \
#     --nesterov True \
#     --scheduler cosine \
#     --seq_length 4 \
#     --batch_size 32 \
#     --checkpoint 25 \
#     --num_workers 6 \
#     --name "ITQIFResNet19_TinyImageNet_Cutout_autoaugment_T4" \
#     --seed 42

###############################################
# ImageNet ResNet-34 T = 4                   #
##############################################

# python3 main.py \
#     --dataset imagenet \
#     --model itqifresnet34 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder copy \
#     --decode mean \
#     --epochs 300 \
#     --optimizer sgd \
#     --momentum 0.9 \
#     --lr 0.1 \
#     --l2 5e-5 \
#     --scheduler cosine \
#     --seq_length 4 \
#     --batch_size 64 \
#     --checkpoint 25 \
#     --num_workers 4 \
#     --name "QIFResNet34_ImageNet_Cutout_T4_ExpScheduler" \
#     --seed 42 \
#     --shuffle False
    # --nesterov True \
    # --ddp True \

# python3 main.py \
#   --dataset imagenet \
#   --model itlifresnet34 \
#   --loss crossentropy \
#   --sg asym_rectangle \
#   --encoder copy \
#   --decode mean \
#   --epochs 300 \
#   --optimizer sgd \
#   --momentum 0.9 \
#   --lr 0.1 \
#   --l2 5e-4 \
#   --nesterov True \
#   --scheduler exp \
#   --seq_length 4 \
#   --batch_size 256 \
#   --checkpoint 25 \
#   --num_workers 16 \
#   --name "LIFResNet34_ImageNet_Cutout_T4_ExpScheduler" \
#   --seed 42 \
#   --ddp True \


##############################################
# CIFAR10-DVS T = 10                         #
##############################################
# python3 main.py \
#     --dataset cifar10dvs \
#     --model itqifresnet19 \
#     --loss crossentropy \
#     --sg asym_rectangle \
#     --encoder identity \
#     --epochs 100 \
#     --optimizer adam \
#     --lr 1e-3 \
#     --l2 5e-4 \
#     --scheduler cosine \
#     --batch_size 32 \
#     --num_workers 8 \
#     --name "ITQIFVGGSNN_Dropout_Cosine_Augmentations_42" \
#     --seed 42

