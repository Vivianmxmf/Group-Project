import numpy as np
import torch
from torch import nn

from .config import HIDDEN_SIZE

PREDICTION_BATCH_SIZE = 16_384


class PairModel(nn.Module):
    def __init__(
        self,
        recurrent_layer: type[nn.RNN] | type[nn.GRU] | type[nn.LSTM],
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.recurrent = recurrent_layer(2, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, returns: torch.Tensor) -> torch.Tensor:
        states, _ = self.recurrent(returns)
        return self.output(states[:, -1]).squeeze(-1)


class RNNModel(PairModel):
    def __init__(self, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__(nn.RNN, hidden_size)


class GRUModel(PairModel):
    def __init__(self, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__(nn.GRU, hidden_size)


class LSTMModel(PairModel):
    def __init__(self, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__(nn.LSTM, hidden_size)


MODEL_CLASSES = {"rnn": RNNModel, "gru": GRUModel, "lstm": LSTMModel}


def pair_forecasts(model: PairModel, inputs: torch.Tensor) -> np.ndarray:
    """Average the predictions from both asset orders."""
    model.eval()
    with torch.no_grad():
        means = [
            (model(batch) + model(batch.flip(2))) / 2
            for batch in inputs.split(PREDICTION_BATCH_SIZE)
        ]
    return np.clip(torch.cat(means).cpu().numpy().astype(float), -1.0, 1.0)
