import torch
from torch import nn

from .cnn_config import CHANNELS, DILATIONS, KERNEL_SIZE

class CNNModel(nn.Module):
    def __init__(self, channels=CHANNELS, kernel_size=KERNEL_SIZE, dilations=DILATIONS) -> None:
        super(CNNModel, self).__init__()
        layers = []
        in_channels = 2
        for dilation in dilations:
            layers += [
                nn.Conv1d(in_channels, channels, kernel_size=kernel_size, padding = 'same', dilation=dilation),
                nn.ReLU(),
            ]
            in_channels = channels
        self.convolutions = nn.Sequential(*layers)
        self.output = nn.Linear(channels, 1)

    def forward(self, returns: torch.Tensor) -> torch.Tensor:
        features = self.convolutions(returns.transpose(1, 2))
        return self.output(features.mean(dim=2)).squeeze(-1)

def parameter_count(model: nn.Module):
    ''' count the number of parameters in the given model '''
    return sum(p.numel() for p in model.parameters())



