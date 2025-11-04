"""Custom layers for enhanced TorchShuffleNet"""
import torch
import torch.nn as nn

class ResidualLinear(nn.Module):
    """Linear layer with residual connection"""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.skip = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.skip(x)