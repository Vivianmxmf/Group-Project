""" Write validation and test predictions of every pair, for the portfolio evaluation.

    Run from the repository root after python -m src.cnn_train:

    python -m src.cnn_predict              # the 1D CNN
    python -m src.cnn_predict --recurrent  # also RNN / GRU / LSTM from checkpoints/recurrent_weights.pt

    Samples are those of src.baselines.build_samples, so the rows are the same as in
    the baseline files. Outputs, with the columns date, coin_a, coin_b, pred:
    results/predictions/pred_cnn{30,60}_{val,test}.csv            mean over the five seeds
    results/predictions/seeds/pred_cnn{w}_seed{s}_{val,test}.csv  one seed
    results/predictions/pred_{rnn,gru,lstm}{30,60}_{val,test}.csv  with --recurrent
    results/cnn/mae_summary.csv                                    MAE of every model and seed
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import build_samples, read_simple_returns
from .cnn_config import CNN_CHECKPOINT_PATH, CNN_RESULTS_DIR, PREDICTIONS_DIR, SEED_PREDICTIONS_DIR
from .cnn_utils import cnn_forecaster_from_checkpoint, read_cnn_checkpoint, save_predictions, window_inputs
from .config import CHECKPOINT_PATH, SEEDS, TRAINING_DATA, WINDOWS
from .model import MODEL_CLASSES, pair_forecasts
from .utils import forecaster_from_checkpoint, read_checkpoint

SPLITS = ("val", "test")


def predict_all(
    returns: pd.DataFrame,
    parts: dict,
    name: str,
    bundle: dict,
    load_model,
    windows: tuple,
    save_seeds: bool,
) -> list[dict]:
    """Predict with every seed, save the mean over seeds, and return the MAE of each."""
    rows = []
    for window in windows:
        inputs = {s: window_inputs(returns, parts[s], window, bundle["training_scale"]) for s in SPLITS}
        targets = {s: parts[s]["target"].to_numpy() for s in SPLITS}
        seed_preds = {s: [] for s in SPLITS}
        for seed in SEEDS:
            model = load_model(bundle, window, seed).model
            row = {"model": name, "window": window, "seed": seed}
            for split in SPLITS:
                pred = pair_forecasts(model, inputs[split])
                seed_preds[split].append(pred)
                row[f"{split}_mae"] = float(np.abs(pred - targets[split]).mean())
                row[f"{split}_rmse"] = float(np.sqrt(np.square(pred - targets[split]).mean()))
                if save_seeds:
                    save_predictions(
                        parts[split], pred,
                        SEED_PREDICTIONS_DIR / f"pred_{name}{window}_seed{seed}_{split}.csv",
                    )
            rows.append(row)

        row = {"model": name, "window": window, "seed": "mean"}
        for split in SPLITS:
            mean_pred = np.mean(seed_preds[split], axis=0)
            row[f"{split}_mae"] = float(np.abs(mean_pred - targets[split]).mean())
            row[f"{split}_rmse"] = float(np.sqrt(np.square(mean_pred - targets[split]).mean()))
            path = PREDICTIONS_DIR / f"pred_{name}{window}_{split}.csv"
            save_predictions(parts[split], mean_pred, path)
            print(f"Saved {path.name}")
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--window", choices=["both", *map(str, WINDOWS)], default="both")
    parser.add_argument("--checkpoint", type=Path, default=CNN_CHECKPOINT_PATH)
    parser.add_argument("--recurrent", action="store_true", help="also export RNN / GRU / LSTM")
    parser.add_argument("--data", type=Path, default=TRAINING_DATA)
    args = parser.parse_args()
    windows = WINDOWS if args.window == "both" else (int(args.window),)

    try:
        returns = read_simple_returns(args.data)
        samples = build_samples(returns)
        parts = {s: samples[samples["split"] == s].reset_index(drop=True) for s in SPLITS}

        rows = predict_all(
            returns, parts, "cnn", read_cnn_checkpoint(args.checkpoint),
            cnn_forecaster_from_checkpoint, windows, save_seeds=True,
        )
        if args.recurrent:
            recurrent = read_checkpoint(CHECKPOINT_PATH)
            for architecture in MODEL_CLASSES:
                rows += predict_all(
                    returns, parts, architecture, recurrent,
                    lambda bundle, window, seed, a=architecture: forecaster_from_checkpoint(bundle, a, window, seed),
                    windows, save_seeds=False,
                )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = pd.DataFrame(rows)
    CNN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(CNN_RESULTS_DIR / "mae_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()