# Encoders

from SNN.Encoders import *
from SNN.transforms import *

from Datasets import *

from AbstractModels.util import *

import torch

from torchvision.transforms import v2 as transforms

import tonic

encoders = {
    'copy': CopyEncoder,
    'identity': IdentityEncoder
}

decoders = {
    'mean': decode_mean,
    'max': decode_max,
    'last': decode_last,
    'first': decode_first,
    'sum': decode_sum,
    'same': decode_same,
    'identity': decode_identity,
}

datasets = {
    'cifar10': CIFAR10,
    'cifar100': CIFAR100,
    'imagenet': ImageNet,
}

neuromorphic_datasets = {
    'cifar10dvs': CIFAR10DVS,
}

dataset_classes = {
    'cifar10': 10,
    'cifar100': 100,
    'imagenet': 1000,
    'cifar10dvs': 10,
}

collate_fns = {
    'cifar10dvs': tonic.collation.PadTensors(batch_first=False),
    'cifar10': None,
    'cifar100': None,
    'imagenet': None,
}

# Data set transformation rules
# If the dataset name is added 'as is', then the transform is applied to both the training and validation set
# If the dataset name is added with '_train' or '_val', then the transform is applied to the training or validation set, respectively
dataset_transforms = {
    'cifar10_train': transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
        Cutout(n_holes=1, length=16),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]),
    ]),
    'cifar10_val': transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    ]),
    'cifar100_train': transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
        Cutout(n_holes=1, length=16),
        transforms.ToImage(),
        transforms.ToDtype(torch.float, scale=True),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761]),
    ]),
    'cifar100_val': transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float, scale=True),
        transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
    ]),
    'imagenet_train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        # transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
        Cutout(n_holes=1, length=16),
        transforms.ToImage(),
        transforms.ToDtype(torch.float, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
    'imagenet_val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToImage(),
        transforms.ToDtype(torch.float, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
    # Neuromorphic Datasets
    'cifar10dvs_train': transforms.Compose([
        torch.as_tensor,
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        # roll(interval=10),
        transforms.ToDtype(torch.float, scale=True)
    ]),
    'cifar10dvs_val': transforms.Compose([
        torch.as_tensor,
        transforms.Resize((48, 48)),
        transforms.ToDtype(torch.float, scale=True)
    ])
}

optimizers = {
    'adam': torch.optim.Adam,
    'sgd': torch.optim.SGD,
}

schedulers = {
    'None': None,
    'cosine': torch.optim.lr_scheduler.CosineAnnealingLR
}

losses = {
    'crossentropy': torch.nn.CrossEntropyLoss,
    'tet': TET_loss,
}

surrogate_gradients = ["asym_rectangle"]