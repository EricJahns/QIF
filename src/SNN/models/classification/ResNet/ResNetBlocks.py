from typing import Callable, Optional
from recordclass import RecordClass

from ....Layers.Neuron import Neuron
from ....Layers.NeuronConfig import NeuronConfig

from ....util import Lift
from ....Normalization import SNNNorm3D

from .util import conv3x3

import torch
from torch import nn
    
class SEWBlock(nn.Module):
    """
    Basic Block structure described in the work
    "Going Deeper With Directly-Trained Larger Spiking Neural Networks"
    """
    expansion: int = 1
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        neuron: Neuron,
        params: RecordClass,
        config: NeuronConfig,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
    
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        
        self.model = nn.Sequential(
            Lift(conv3x3(in_channels, out_channels, stride)),
            Lift(norm_layer(out_channels)) if not issubclass(norm_layer, SNNNorm3D) else norm_layer(out_channels, v_th=params.v_th),
            Lift(neuron(params, config)),
            Lift(conv3x3(out_channels, out_channels)),
            Lift(norm_layer(out_channels)) if not issubclass(norm_layer, SNNNorm3D) else norm_layer(out_channels, v_th=params.v_th),
            Lift(neuron(params, config)),
        )

        self.stride = stride
        self.shortcut = downsample if downsample is not None else nn.Identity()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        basic_block = self.model(x)
        shortcut = self.shortcut(x)     

        out = basic_block + shortcut

        return out