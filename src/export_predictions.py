"""Write model predictions for every validation and test sample.

Run from the repository root:

    python -m src.export_predictions                  # all models, both windows, mean over 5 seeds
    python -m src.export_predictions --model gru --window 30 --seed 11

The samples are those of src.baselines.build_samples, so the rows are exactly
the rows of the baseline files. Each model in checkpoints/recurrent_weights.pt
predicts with src.model.pair_forecasts (both asset orders, clipped to [-1, 1]).

Outputs, with the columns date, coin_a, coin_b, pred (like the baselines):
    results/predictions/pred_{model}{window}_{val,test}.csv          mean over seeds
    results/predictions/pred_{model}{window}_seed{s}_{val,test}.csv  with --seed
"""
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

from .baselines import PREDICTIONS_DIR, build_samples, read_simple_returns
from .config import CHECKPOINT_PATH, SEEDS, TRAINING_DATA, WINDOWS
from .model import MODEL_CLASSES, pair_forecasts
from .utils import forecaster_from_checkpoint, read_checkpoint, scaled_tensor

SPLITS = ("val", "test")

def window_inputs(returns: pd.DataFrame, samples: pd.DataFrame, window: int, scale: float):
    values = returns.to_numpy(dtype=float)
    columns = {name: i for i, name in enumerate(returns.columns)}
    days = returns.index.get_indexer(samples['date'])
    pairs = np.column_stack([samples['coin_a'].map(columns), samples['coin_b'].map(columns)])
    rows = days[:, None] + np.arange(1 - window, 1)
    inputs = values[rows[:, :, None], pairs[:, None, :]]
    if (rows < 0).any() or not np.isfinite(inputs).all():
        raise ValueError("An input window is incomplete.")
    return scaled_tensor(inputs, scale)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["all", *MODEL_CLASSES], default="all")
    parser.add_argument("--window", choices=["both", *map(str, WINDOWS)], default="both")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="one seed (default: mean of all five)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--data", type=Path, default=TRAINING_DATA)
    args = parser.parse_args()
    architectures = MODEL_CLASSES if args.model == "all" else (args.model,)
    windows = WINDOWS if args.window == "both" else (int(args.window),)
    seeds = SEEDS if args.seed is None else (args.seed,)
    suffix = "" if args.seed is None else f"_seed{args.seed}"

    try:
        returns = read_simple_returns(args.data)
        samples = build_samples(returns)
        bundle = read_checkpoint(args.checkpoint)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        part = (
            samples[samples["split"] == split].reset_index(drop=True))
        for window in windows:
            inputs = window_inputs(returns, part, window, bundle["training_scale"])
            for architecture in architectures:
                preds = [
                    pair_forecasts(forecaster_from_checkpoint(bundle, architecture, window, seed).model, inputs)
                    for seed in seeds
                ]
                frame = part[["date", "coin_a", "coin_b"]].copy()
                frame["pred"] = np.mean(preds, axis=0)
                path = PREDICTIONS_DIR / f"pred_{architecture}{window}{suffix}_{split}.csv"
                frame.to_csv(path, index=False, date_format="%Y-%m-%d", float_format="%.6f")
                mae = np.abs(frame["pred"] - part["target"]).mean()
                print(f"Saved {path.name}  ({len(frame)} rows, MAE {mae:.4f})")

if __name__ == "__main__":
    main()
