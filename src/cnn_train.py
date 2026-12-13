"""Train the 1D CNN and use validation error to choose the best epoch.

Run from the repository root:

    python -m src.cnn_train                        # both windows, all five seeds
    python -m src.cnn_train --window 30 --seed 11  # one model

Samples, scale and training loop are those of src/train.py; only the model differs.
Weights go to checkpoints/cnn_weights.pt. Models already in that file are kept,
so models can be trained one at a time.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from torch.nn.functional import mse_loss

from .baselines import build_samples, read_simple_returns
from .cnn_config import CNN_CHECKPOINT_PATH, CNN_RESULTS_DIR
from .cnn_model import CNNModel, parameter_count
from .cnn_utils import cnn_bundle, read_cnn_checkpoint, training_scale, window_inputs
from .config import (
    BATCH_SIZE,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    SEEDS,
    TRAIN_END,
    TRAINING_DATA,
    VALIDATION_END,
    WINDOWS,
)
from .model import pair_forecasts
from .utils import checkpoint_key

def training_examples(data_path: Path, window: int) -> tuple:
    """Train and validation inputs and targets, with the sample rules of src/train.py.

    The test year is never used here.
    """
    returns = read_simple_returns(data_path)
    samples = build_samples(returns)
    scale = training_scale(returns)
    train = samples[samples["split"] == "train"]
    val = samples[samples["split"] == "val"]
    x_train = window_inputs(returns, train, window, scale)
    x_val = window_inputs(returns, val, window, scale)
    y_train = torch.from_numpy(train["target"].to_numpy().astype(np.float32))
    y_val = val["target"].to_numpy()
    return x_train, y_train, x_val, y_val, scale


def fit(window: int, seed: int, data_path: Path = TRAINING_DATA) -> tuple[dict, float, dict]:
    """The training loop of src/train.py with the CNN in place of the recurrent layer."""
    x_train, y_train, x_val, y_val, scale = training_examples(data_path, window)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = CNNModel()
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
        "architecture": "cnn",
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
        "parameters": parameter_count(model),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
    }
    return run, scale, training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", choices=["both", *map(str, WINDOWS)], default="both")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="one seed (default: all five)")
    parser.add_argument("--data", type=Path, default=TRAINING_DATA)
    parser.add_argument("--output", type=Path, default=CNN_CHECKPOINT_PATH)
    args = parser.parse_args()
    windows = WINDOWS if args.window == "both" else (int(args.window),)
    seeds = SEEDS if args.seed is None else (args.seed,)

    models = {}
    if args.output.exists():
        models = read_cnn_checkpoint(args.output)["models"]

    try:
        for window in windows:
            for seed in seeds:
                key = checkpoint_key("cnn", window, seed)
                print(f"--- {key}")
                run, scale, training = fit(window, seed, args.data)
                models[key] = run
                # Save after every model so a stopped run keeps what it has finished.
                args.output.parent.mkdir(parents=True, exist_ok=True)
                torch.save(cnn_bundle(scale, models, training), args.output)
                print(f"Saved best epoch {run['best_epoch']} of {key} to {args.output}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = pd.DataFrame(
        [
            {k: m[k] for k in ("window_days", "seed", "val_mse", "best_epoch", "epochs")}
            for m in models.values()
        ]
    ).sort_values(["window_days", "seed"])
    CNN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(CNN_RESULTS_DIR / "training_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()



