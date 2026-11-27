import torch
import torch.nn as nn

class Neuron(nn.Module):
    layer: int = 0
    """
    Base class for Spiking Neurons (SNNs).
    """
    def __init__(self):
        super(Neuron, self).__init__()
        self.spikes: int = None
        self.spike_rate: float = None
        self.numel: int = None
        Neuron.layer += 1
        self.count = 0
        self.layer = Neuron.layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass
        
    def initial_state(self, input_tensor: torch.Tensor):
        pass

    def updates_spikes(self, spikes: float, numel: int) -> None:
        if self.numel is None:
            self.numel = numel
            
        if self.spikes is None:
            self.spikes = spikes
        else:
            self.spikes += spikes

    def reset_spikes(self) -> None:
        self.spikes = None
