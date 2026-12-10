"""Run one or more trained models on a CSV of daily simple returns."""

import argparse
from itertools import product
from pathlib import Path
import sys

import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CHECKPOINT_PATH, DEMO_INPUT, DEMO_OUTPUT, SEEDS, WINDOWS
from src.model import MODEL_CLASSES
from src.utils import forecaster_from_checkpoint, read_checkpoint, read_daily_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEMO_INPUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=DEMO_OUTPUT)
    parser.add_argument("--model", choices=["all", *MODEL_CLASSES], default="all")
    parser.add_argument(
        "--window", choices=["both", *map(str, WINDOWS)], default="both"
    )
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    args = parser.parse_args()

    torch.set_num_threads(1)
    architectures = MODEL_CLASSES if args.model == "all" else (args.model,)
    windows = WINDOWS if args.window == "both" else (int(args.window),)
    rows = []
    try:
        inputs = read_daily_csv(args.input)
        if len(inputs.columns) != 2:
            raise ValueError("Expected a date column followed by exactly two assets.")
        returns = inputs.to_numpy(dtype=float)
        as_of = inputs.index[-1]
        bundle = read_checkpoint(args.checkpoint)
        for architecture, window in product(architectures, windows):
            forecaster = forecaster_from_checkpoint(
                bundle, architecture, window, args.seed
            )
            rows.append(
                {
                    "model": architecture,
                    "window_days": window,
                    "seed": args.seed,
                    "asset_1": inputs.columns[0],
                    "asset_2": inputs.columns[1],
                    "input_end": as_of.date(),
                    "forecast_start": (as_of + pd.Timedelta(days=1)).date(),
                    "forecast_end": (
                        as_of + pd.Timedelta(days=forecaster.horizon_days)
                    ).date(),
                    "horizon_days": forecaster.horizon_days,
                    "predicted_correlation": forecaster.predict(returns)[0],
                }
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    predictions = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, float_format="%.9f")
    print(
        predictions[["model", "window_days", "predicted_correlation"]].to_string(
            index=False
        )
    )
    print(f"Saved {len(predictions)} forecasts to {args.output}")


if __name__ == "__main__":
    main()
