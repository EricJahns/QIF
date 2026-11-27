from AbstractModels.Config import Config
from AbstractModels.SpikingConvolutionNetwork import SpikingConvolutionNetwork
from AbstractModels.Trainer import Trainer

import torch
import torch.multiprocessing as mp
from torch.distributed import init_process_group, destroy_process_group

import numpy as np
import os

from collections import defaultdict

from datetime import timedelta

def main() -> None:
    config: Config = Config()

    seed = config.get_seed()

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.serialization.add_safe_globals([torch.optim.lr_scheduler.CosineAnnealingLR, torch.optim.Adam, torch.optim.SGD, defaultdict, dict, torch.optim.lr_scheduler.ReduceLROnPlateau])
    torch.backends.cudnn.deterministic = True

    if config.use_ddp():
        distributed_train(config)
    elif config.validate():
        model: SpikingConvolutionNetwork = config.initialize_model()
        validate(model, config)
    else:
        model: SpikingConvolutionNetwork = config.initialize_model()
        train(model, config)

def train(model: SpikingConvolutionNetwork, config: Config) -> None:
    optimizer = config.get_optimizer()
    scheduler = config.get_scheduler(optimizer=optimizer)
    
    trainer = Trainer(model)

    trainer.fit(
        epochs=config.get_epochs(),
        train_loader=config.get_dataloader(train=True), 
        val_loader=config.get_dataloader(train=False), 
        optimizer=optimizer, 
        criterion=config.get_criterion(),
        model_dir=config.get_model_dir(),
        config=config,
        scheduler=scheduler
    )

def validate(model: SpikingConvolutionNetwork, config: Config) -> tuple[float, float, float, float]:    
    trainer = Trainer(model)

    return trainer.validate(
        val_loader=config.get_dataloader(train=False),
        criterion=config.get_criterion(),
        config=config
    )

def distributed_train(config: Config) -> None:
    world_size = torch.cuda.device_count()
    print(f"Training on {world_size} GPUs")
    mp.spawn(_distributed_train, args=(world_size, config), nprocs=world_size)

def ddp_setup(rank, world_size):
    """
    Args:
        rank: Unique identifier of each process
        world_size: Total number of processes
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    torch.cuda.set_device(rank)
    init_process_group(backend="nccl", rank=rank, world_size=world_size, timeout=timedelta(minutes=30))

def _distributed_train(rank: int, world_size: int, config: Config) -> None:
    ddp_setup(rank, world_size)

    model: SpikingConvolutionNetwork = config.initialize_model(rank)
    optimizer = config.get_optimizer(world_size)
    scheduler = config.get_scheduler(optimizer=optimizer)
    
    trainer = Trainer(model)

    trainer.fit(
        epochs=config.get_epochs(),
        train_loader=config.get_dataloader(train=True, distributed=True), 
        val_loader=config.get_dataloader(train=False, distributed=True), 
        optimizer=optimizer, 
        criterion=config.get_criterion(),
        model_dir=config.get_model_dir(),
        config=config,
        scheduler=scheduler,
        gpu_id=rank,
        distributed_training=True
    )

    destroy_process_group()

if __name__ == '__main__':
    main()
