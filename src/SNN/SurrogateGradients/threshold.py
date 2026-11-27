from .AsymRectangle import asym_rectangle_fn

import torch

def threshold(x: torch.Tensor, method: str = "super", alpha: float = 0.01, beta: float | None = None) -> torch.Tensor:
    if method == "asym_rectangle":
        return asym_rectangle_fn(x, alpha, beta)
    else:
        raise NotImplementedError(f"Threshold method {method} not implemented.")
    

    
