from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import CHECKPOINT_PATH, HIDDEN_SIZE, HORIZON_DAYS
from .model import MODEL_CLASSES, PairModel, pair_forecasts

CHECKPOINT_VERSION = 1


def checkpoint_key(architecture: str, window_days: int, seed: int) -> str:
    return f"{architecture}_{window_days}_seed{seed}"


def checkpoint_bundle(
    training_scale: float,
    models: dict,
    training: dict,
    hidden_size: int = HIDDEN_SIZE,
) -> dict:
    return {
        "format_version": CHECKPOINT_VERSION,
        "training_scale": training_scale,
        "hidden_size": hidden_size,
        "horizon_days": HORIZON_DAYS,
        "models": models,
        "training": training,
    }


def read_checkpoint(path: str | Path = CHECKPOINT_PATH) -> dict:
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(bundle, dict)
        or bundle.get("format_version") != CHECKPOINT_VERSION
    ):
        raise ValueError("Unsupported checkpoint format.")
    return bundle


def read_daily_csv(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col="date", parse_dates=True)
    dates = frame.index
    if (
        not len(dates)
        or not isinstance(dates, pd.DatetimeIndex)
        or not dates.equals(pd.date_range(dates[0], dates[-1]))
    ):
        raise ValueError("Expected one row per calendar day, in ascending order.")
    return frame


def scaled_tensor(returns: np.ndarray, training_scale: float) -> torch.Tensor:
    return torch.from_numpy((returns.astype(float) / training_scale).astype(np.float32))


@dataclass(frozen=True)
class Forecaster:
    model: PairModel
    window_days: int
    horizon_days: int
    training_scale: float

    def predict(self, returns: np.ndarray) -> np.ndarray:
        """Accept simple decimal returns shaped (days, 2) or (batch, days, 2)."""
        values = np.asarray(returns, dtype=float)
        if values.ndim == 2:
            values = values[None, ...]
        if (
            values.ndim != 3
            or values.shape[0] == 0
            or values.shape[-1] != 2
            or values.shape[1] < self.window_days
        ):
            raise ValueError(
                f"Expected at least {self.window_days} days for two assets."
            )
        recent = values[:, -self.window_days :, :]
        if not np.isfinite(recent).all():
            raise ValueError("The selected return window must be finite and complete.")
        return pair_forecasts(self.model, scaled_tensor(recent, self.training_scale))


def forecaster_from_checkpoint(
    bundle: dict, architecture: str, window_days: int, seed: int
) -> Forecaster:
    key = checkpoint_key(architecture, window_days, seed)
    if key not in bundle["models"]:
        raise ValueError(f"Checkpoint does not contain {key}.")
    model = MODEL_CLASSES[architecture](bundle["hidden_size"])
    model.load_state_dict(bundle["models"][key]["model_state_dict"])
    model.eval()
    return Forecaster(
        model, window_days, bundle["horizon_days"], bundle["training_scale"]
    )


def load_forecaster(
    architecture: str,
    window_days: int,
    seed: int = 11,
    checkpoint_path: str | Path = CHECKPOINT_PATH,
) -> Forecaster:
    return forecaster_from_checkpoint(
        read_checkpoint(checkpoint_path), architecture, window_days, seed
    )
