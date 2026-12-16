"""Train a model and use validation error to choose the best epoch."""

import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import mse_loss

from .config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    DATA_START,
    HIDDEN_SIZE,
    HORIZON_DAYS,
    LEARNING_RATE,
    MAX_EPOCHS,
    PACKAGE_ROOT,
    PATIENCE,
    SEEDS,
    TRAIN_END,
    TRAINING_DATA,
    VALIDATION_END,
    WINDOWS,
)
from .model import MODEL_CLASSES, pair_forecasts
from .utils import checkpoint_bundle, checkpoint_key, read_daily_csv, scaled_tensor

FLAT = 1e-12


def window_views(values: np.ndarray, length: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(values, length, axis=0)


def moving_assets(values: np.ndarray, length: int) -> np.ndarray:
    moves = np.zeros_like(values, dtype=bool)
    moves[length - 1 :] = window_views(values, length).std(axis=2) > FLAT
    return moves


def future_correlations(values: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    future = window_views(values, HORIZON_DAYS)
    spread = future.std(axis=2)
    centred = future - future.mean(axis=2, keepdims=True)
    scaled = centred / np.where(spread > FLAT, spread, np.nan)[:, :, None]
    correlations = scaled @ scaled.transpose(0, 2, 1) / HORIZON_DAYS
    targets = np.full((len(values), len(pairs)), np.nan)
    # The target for day t uses returns starting on day t + 1.
    targets[:-HORIZON_DAYS] = np.clip(correlations[1:, pairs[:, 0], pairs[:, 1]], -1, 1)
    return targets


def split_inputs(
    values: np.ndarray,
    pairs: np.ndarray,
    targets: np.ndarray,
    in_split: np.ndarray,
    window: int,
    scale: float,
) -> tuple[torch.Tensor, np.ndarray]:
    days, pair_indices = np.nonzero(in_split[:, None] & np.isfinite(targets))
    if not len(days):
        raise ValueError("No complete samples in the requested split.")
    rows = days[:, None] + np.arange(1 - window, 1)
    inputs = values[rows[:, :, None], pairs[pair_indices][:, None, :]]
    return scaled_tensor(inputs, scale), targets[days, pair_indices]


def training_examples(data_path: Path, window: int) -> tuple:
    logs = read_daily_csv(data_path).loc[DATA_START:VALIDATION_END]
    if (
        not logs.index.equals(pd.date_range(DATA_START, VALIDATION_END))
        or len(logs.columns) < 2
    ):
        raise ValueError("Expected at least two assets and full coverage of 2019–2023.")
    returns = np.expm1(logs).to_numpy(dtype=float).copy()
    if np.isinf(returns).any():
        raise ValueError("Returns must be finite where observed.")
    dates = logs.index
    train_end = pd.Timestamp(TRAIN_END)
    target_end = dates + pd.Timedelta(days=HORIZON_DAYS)
    scale = float(np.nanstd(returns[dates <= train_end]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The training scale must be finite and positive.")

    pairs = np.array(list(combinations(range(returns.shape[1]), 2)))
    targets = future_correlations(returns, pairs)
    eligible = moving_assets(returns, WINDOWS[0]) & moving_assets(returns, WINDOWS[1])
    targets = np.where(eligible[:, pairs].all(axis=2), targets, np.nan)
    train = target_end <= train_end
    val = (dates >= train_end) & (target_end <= pd.Timestamp(VALIDATION_END))
    x_train, y_train = split_inputs(returns, pairs, targets, train, window, scale)
    x_val, y_val = split_inputs(returns, pairs, targets, val, window, scale)
    return x_train, torch.from_numpy(y_train.astype(np.float32)), x_val, y_val, scale


def fit(
    architecture: str,
    window: int,
    seed: int,
    data_path: Path,
    hidden_size: int = HIDDEN_SIZE,
) -> dict:
    x_train, y_train, x_val, y_val, scale = training_examples(data_path, window)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = MODEL_CLASSES[architecture](hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    count = len(y_train)
    best_mse = np.inf
    best_epoch = 0
    weights = None

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        # Train on each pair in both asset orders.
        order = torch.randperm(2 * count, generator=shuffle)
        for batch in order.split(BATCH_SIZE):
            rows = batch % count
            x = x_train[rows]
            x = torch.where((batch >= count)[:, None, None], x.flip(2), x)
            optimizer.zero_grad()
            mse_loss(model(x), y_train[rows]).backward()
            optimizer.step()

        error = pair_forecasts(model, x_val) - y_val
        mse = float((error**2).mean())
        print(f"Epoch {epoch:2d}  validation MSE {mse:.9f}", flush=True)
        if mse < best_mse:
            best_mse = mse
            best_epoch = epoch
            weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break

    if weights is None:
        raise RuntimeError("No epoch produced a finite validation error.")
    run = {
        "architecture": architecture,
        "window_days": window,
        "seed": seed,
        "val_mse": best_mse,
        "best_epoch": best_epoch,
        "epochs": epoch,
        "model_state_dict": weights,
    }
    training = {
        "train_label_end": TRAIN_END,
        "validation_label_end": VALIDATION_END,
        "train_samples": count,
        "validation_samples": len(y_val),
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
    }
    return checkpoint_bundle(
        scale, {checkpoint_key(architecture, window, seed): run}, training,
        hidden_size=hidden_size,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_CLASSES)
    parser.add_argument("--window", required=True, type=int, choices=WINDOWS)
    parser.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    parser.add_argument("--hidden-size", type=int, choices=(8, 16, 32), default=HIDDEN_SIZE)
    parser.add_argument("--data", type=Path, default=TRAINING_DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    key = checkpoint_key(args.model, args.window, args.seed)
    suffix = "" if args.hidden_size == HIDDEN_SIZE else f"_hidden{args.hidden_size}"
    save_path = args.output or PACKAGE_ROOT / "results" / f"retrained_{key}{suffix}.pt"
    if save_path.resolve() == CHECKPOINT_PATH:
        parser.error("Choose a different path to preserve the bundled checkpoint.")
    try:
        bundle = fit(args.model, args.window, args.seed, args.data, hidden_size=args.hidden_size)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, save_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved best epoch {bundle['models'][key]['best_epoch']} to {save_path}")


if __name__ == "__main__":
    main()
