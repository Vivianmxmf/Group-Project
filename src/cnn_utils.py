from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import torch

from .cnn_config import CHANNELS, CNN_CHECKPOINT_PATH, DILATIONS, KERNEL_SIZE
from .cnn_model import CNNModel
from .config import HORIZON_DAYS, TRAIN_END
from .utils import Forecaster, checkpoint_key, scaled_tensor

CNN_CHECKPOINT_VERSION = 1


def training_scale(returns: pd.DataFrame) -> float:
    """Standard deviation of all simple returns up to the end of training, as in src/train.py."""
    return float(np.nanstd(returns.loc[:TRAIN_END].to_numpy(dtype=float)))


def window_inputs(
    returns: pd.DataFrame, samples: pd.DataFrame, window: int, scale: float
) -> torch.Tensor:
    """Returns of coin_a and coin_b over the `window` days ending on each sample date."""
    values = returns.to_numpy(dtype=float)
    columns = {name: i for i, name in enumerate(returns.columns)}
    days = returns.index.get_indexer(samples["date"])
    if (days < 0).any():
        raise ValueError("A sample date is not in the return data.")
    pairs = np.column_stack(
        [samples["coin_a"].map(columns), samples["coin_b"].map(columns)]
    )
    rows = days[:, None] + np.arange(1 - window, 1)
    if (rows < 0).any():
        raise ValueError("A sample starts before the first day of data.")
    inputs = values[rows[:, :, None], pairs[:, None, :]]
    if not np.isfinite(inputs).all():
        raise ValueError("An input window has a missing return.")
    return scaled_tensor(inputs, scale)


def save_predictions(samples: pd.DataFrame, pred: np.ndarray, path: Path) -> None:
    """Write date, coin_a, coin_b, pred: the format of results/predictions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = samples[["date", "coin_a", "coin_b"]].copy()
    frame["pred"] = pred
    frame.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.6f")


def cnn_bundle(training_scale: float, models: dict, training: dict) -> dict:
    return {
        "format_version": CNN_CHECKPOINT_VERSION,
        "training_scale": training_scale,
        "channels": CHANNELS,
        "kernel_size": KERNEL_SIZE,
        "dilations": list(DILATIONS),
        "horizon_days": HORIZON_DAYS,
        "models": models,
        "training": training,
    }


def read_cnn_checkpoint(path: Union[str, Path]=CNN_CHECKPOINT_PATH) -> dict:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(bundle, dict)
        or bundle.get("format_version") != CNN_CHECKPOINT_VERSION
    ):
        raise ValueError("Unsupported CNN checkpoint format.")
    return bundle


def cnn_forecaster_from_checkpoint(bundle: dict, window_days: int, seed: int) -> Forecaster:
    key = checkpoint_key("cnn", window_days, seed)
    if key not in bundle["models"]:
        raise ValueError(f"Checkpoint does not contain {key}. Run python -m src.cnn_train first.")
    model = CNNModel(bundle["channels"], bundle["kernel_size"], tuple(bundle["dilations"]))
    model.load_state_dict(bundle["models"][key]["model_state_dict"])
    model.eval()
    return Forecaster(model, window_days, bundle["horizon_days"], bundle["training_scale"])


def load_cnn_forecaster(
    window_days: int, seed: int = 11, checkpoint_path: Union[str, Path] = CNN_CHECKPOINT_PATH
) -> Forecaster:
    return cnn_forecaster_from_checkpoint(read_cnn_checkpoint(checkpoint_path), window_days, seed)