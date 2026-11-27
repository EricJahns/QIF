from recordclass import RecordClass

import torch

class QIFState(RecordClass):
    """State of a feed forward Quadratic LIF neuron

    Parameters:
        v (torch.Tensor): membrane potential
    """

    v: torch.Tensor