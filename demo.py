import argparse
import json
import os

# PyTorch and XGBoost each ship their own OpenMP library. On Apple-silicon Macs,
# using both in one process can crash with a segmentation fault. Loading XGBoost
# first and using one OpenMP thread avoids the clash; the demo is small, so speed
# is unaffected.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import xgboost  # noqa: F401,E402

import pandas as pd
import torch

from src.baselines import (
    XGB_META_PATH,
    add_features,
    load_xgb,
    predict_xgb,
    read_simple_returns,
    rolling_prediction,
)
from src.cnn_utils import cnn_forecaster_from_checkpoint, read_cnn_checkpoint
from src.config import DEMO_INPUT, DEMO_OUTPUT, HORIZON_DAYS, SEEDS, TRAINING_DATA, WINDOWS
from src.model import MODEL_CLASSES
from src.utils import forecaster_from_checkpoint, read_checkpoint, read_daily_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all saved models on the bundled BTC/ETH sample."
    )
    parser.parse_args()
    torch.set_num_threads(1)
    inputs = read_daily_csv(DEMO_INPUT)
    values = inputs.to_numpy(dtype=float)
    as_of = inputs.index[-1]
    seed = SEEDS[0]
    rows = []

    def record(model, window, prediction, model_seed=""):
        rows.append(
            {
                "model": model,
                "window_days": window,
                "seed": model_seed,
                "asset_1": inputs.columns[0],
                "asset_2": inputs.columns[1],
                "input_end": as_of.date(),
                "forecast_start": (as_of + pd.Timedelta(days=1)).date(),
                "forecast_end": (as_of + pd.Timedelta(days=HORIZON_DAYS)).date(),
                "horizon_days": HORIZON_DAYS,
                "predicted_correlation": float(prediction),
            }
        )

    recurrent = read_checkpoint()
    for model in MODEL_CLASSES:
        for window in WINDOWS:
            forecast = forecaster_from_checkpoint(recurrent, model, window, seed)
            record(model, window, forecast.predict(values)[0], seed)

    cnn = read_cnn_checkpoint()
    for window in WINDOWS:
        forecast = cnn_forecaster_from_checkpoint(cnn, window, seed)
        record("cnn", window, forecast.predict(values)[0], seed)

    history = read_simple_returns(TRAINING_DATA).loc[:as_of]
    pair = pd.DataFrame(
        {"date": [as_of], "coin_a": [inputs.columns[0]], "coin_b": [inputs.columns[1]]}
    )
    features = add_features(history, pair)
    metadata = json.loads(XGB_META_PATH.read_text())
    lookback = metadata["rollcorr_lookback_days"]
    record("mean", "", metadata["train_mean_target"])
    record("rollcorr30", 30, rolling_prediction(features, 30)[0])
    record("rollcorr", lookback, rolling_prediction(features, lookback)[0])
    record("xgb", "", predict_xgb(load_xgb(), features)[0])

    predictions = pd.DataFrame(rows)
    DEMO_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(DEMO_OUTPUT, index=False, float_format="%.9f")
    print(predictions[["model", "window_days", "predicted_correlation"]].to_string(index=False))
    print(f"Saved {len(predictions)} forecasts to {DEMO_OUTPUT}")


if __name__ == "__main__":
    main()
