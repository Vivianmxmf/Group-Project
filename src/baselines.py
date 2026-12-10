"""Non-neural baselines and XGBoost for the next-20-day pair correlation.

Run from the repository root:

    python -m src.baselines            # all methods
    python -m src.baselines --skip-xgb # baselines only

Samples follow the same rules as src/train.py: simple returns; a pair is used on
day t when both assets moved in each of the past 30 and 60 days; the target is the
correlation over days t+1..t+20; a split is set by where the target window falls.
The test split (2024) applies the same rule after validation.

Methods
    mean        average training target for every sample
    rollcorr    pair correlation over the past k days, k chosen on validation
    rollcorr30  pair correlation over the past 30 days (same input length as the RNNs)
    xgb         XGBoost on features computed from data up to day t only

Outputs
    results/predictions/pred_{method}_{val,test}.csv   columns: date, coin_a, coin_b, pred
    results/baselines/mae_summary.csv                  MAE of each method on val and test
    results/baselines/rollcorr_lookbacks.csv           MAE of every lookback tried
    results/baselines/xgb_depths.csv                   val MAE of every tree depth tried
    results/baselines/feature_importance.{csv,png}     XGBoost gain importance
    checkpoints/xgb_model.json                         trained XGBoost booster
    checkpoints/xgb_model_meta.json                    features and chosen settings
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DATA_START,
    HORIZON_DAYS,
    PACKAGE_ROOT,
    TRAIN_END,
    TRAINING_DATA,
    VALIDATION_END,
    WINDOWS,
)

TEST_END = "2024-12-31"
FLAT = 1e-12  # same threshold as src/train.py
SPLITS = ("train", "val", "test")

RESULTS_DIR = PACKAGE_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
BASELINE_DIR = RESULTS_DIR / "baselines"
XGB_PATH = PACKAGE_ROOT / "checkpoints" / "xgb_model.json"
XGB_META_PATH = PACKAGE_ROOT / "checkpoints" / "xgb_model_meta.json"

ROLLING_LOOKBACKS = (20, 30, 60, 90, 120, 180, 250)
FEATURE_LOOKBACKS = (10, 30, 60, 90, 180)
XGB_FEATURES = [f"corr_{k}" for k in FEATURE_LOOKBACKS] + [
    "vol30_a",
    "vol30_b",
    "btc_corr30_a",
    "btc_corr30_b",
    "btc_vol30",
]
XGB_DEPTHS = (3, 4, 5, 6)
XGB_PARAMS = {
    "n_estimators": 1000,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "reg:squarederror",
    "eval_metric": "mae",
    "early_stopping_rounds": 50,
    "random_state": 0,
}
BTC = "BTCUSDT"


def mae(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(target) - np.asarray(pred))))


# --- Samples (same rules as src/train.py) -----------------------------------


def read_simple_returns(path: str | Path) -> pd.DataFrame:
    """Daily simple returns for every asset, 2019 through 2024."""
    logs = pd.read_csv(path, index_col="date", parse_dates=True).loc[DATA_START:TEST_END]
    if not logs.index.equals(pd.date_range(DATA_START, TEST_END)):
        raise ValueError("Expected one row per calendar day from 2019 through 2024.")
    return np.expm1(logs)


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


def build_samples(returns: pd.DataFrame) -> pd.DataFrame:
    """One row per (day t, pair): date, coin_a, coin_b, split, target.

    Rows are ordered by split, then day, then pair, as in src/train.py.
    """
    values = returns.to_numpy(dtype=float)
    assets = np.asarray(returns.columns)
    pairs = np.array(list(combinations(range(values.shape[1]), 2)))
    targets = future_correlations(values, pairs)
    eligible = moving_assets(values, WINDOWS[0]) & moving_assets(values, WINDOWS[1])
    targets = np.where(eligible[:, pairs].all(axis=2), targets, np.nan)

    dates = returns.index
    target_end = dates + pd.Timedelta(days=HORIZON_DAYS)
    masks = {
        "train": target_end <= pd.Timestamp(TRAIN_END),
        "val": (dates >= pd.Timestamp(TRAIN_END))
        & (target_end <= pd.Timestamp(VALIDATION_END)),
        "test": (dates >= pd.Timestamp(VALIDATION_END))
        & (target_end <= pd.Timestamp(TEST_END)),
    }
    frames = []
    for split, mask in masks.items():
        days, pair_index = np.nonzero(np.asarray(mask)[:, None] & np.isfinite(targets))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates[days],
                    "coin_a": assets[pairs[pair_index, 0]],
                    "coin_b": assets[pairs[pair_index, 1]],
                    "split": split,
                    "target": targets[days, pair_index],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# --- Features (data up to day t only) ---------------------------------------


def add_features(returns: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """Rolling correlations, volatilities and BTC links, each known at the end of day t.

    Windows longer than the input can reach back before the start of a split; that is
    past data, so nothing leaks from the future. A window with a gap gives NaN.
    """
    out = samples.copy()
    position = returns.index.get_indexer(out["date"])
    lookbacks = sorted(set(ROLLING_LOOKBACKS) | set(FEATURE_LOOKBACKS))
    vol30 = returns.rolling(30).std()
    btc = returns[BTC]
    btc_corr30 = pd.DataFrame({c: returns[c].rolling(30).corr(btc) for c in returns.columns})
    btc_vol30 = btc.rolling(30).std().to_numpy()

    columns = {f"corr_{k}": np.full(len(out), np.nan) for k in lookbacks}
    for name in ["vol30_a", "vol30_b", "btc_corr30_a", "btc_corr30_b"]:
        columns[name] = np.full(len(out), np.nan)
    for (a, b), group in out.groupby(["coin_a", "coin_b"], sort=False):
        rows = group.index.to_numpy()
        at = position[rows]
        for k in lookbacks:
            columns[f"corr_{k}"][rows] = returns[a].rolling(k).corr(returns[b]).to_numpy()[at]
        columns["vol30_a"][rows] = vol30[a].to_numpy()[at]
        columns["vol30_b"][rows] = vol30[b].to_numpy()[at]
        columns["btc_corr30_a"][rows] = btc_corr30[a].to_numpy()[at]
        columns["btc_corr30_b"][rows] = btc_corr30[b].to_numpy()[at]
    columns["btc_vol30"] = btc_vol30[position]
    for name, values in columns.items():
        out[name] = values
    return out


# --- Methods -----------------------------------------------------------------


def rolling_prediction(frame: pd.DataFrame, lookback: int) -> np.ndarray:
    """Past-lookback correlation; falls back to the 30-day value when the window has a gap."""
    pred = frame[f"corr_{lookback}"].to_numpy()
    return np.where(np.isnan(pred), frame["corr_30"].to_numpy(), pred)


def predict_xgb(booster, frame: pd.DataFrame) -> np.ndarray:
    import xgboost as xgb

    return np.clip(booster.predict(xgb.DMatrix(frame[XGB_FEATURES])), -1.0, 1.0)


def load_xgb(path: str | Path = XGB_PATH):
    """Load the saved booster; use with add_features() and predict_xgb()."""
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def train_xgb(train: pd.DataFrame, val: pd.DataFrame) -> tuple:
    """Fit one model per depth with early stopping on val MAE; keep the best."""
    import xgboost as xgb

    rows, best = [], None
    for depth in XGB_DEPTHS:
        model = xgb.XGBRegressor(max_depth=depth, **XGB_PARAMS)
        model.fit(
            train[XGB_FEATURES],
            train["target"],
            eval_set=[(val[XGB_FEATURES], val["target"])],
            verbose=False,
        )
        n_trees = int(model.best_iteration) + 1
        booster = model.get_booster()[:n_trees]  # keep only the trees up to the best round
        val_mae = mae(val["target"], predict_xgb(booster, val))
        rows.append({"max_depth": depth, "n_trees": n_trees, "val_mae": val_mae})
        print(f"xgb depth {depth}: {n_trees} trees, val MAE {val_mae:.4f}", flush=True)
        if best is None or val_mae < best["val_mae"]:
            best = {"val_mae": val_mae, "max_depth": depth, "n_trees": n_trees, "booster": booster}
    return best, pd.DataFrame(rows)


# --- Output ------------------------------------------------------------------


def write_predictions(frame: pd.DataFrame, pred: np.ndarray, path: Path) -> None:
    pd.DataFrame(
        {
            "date": frame["date"].dt.strftime("%Y-%m-%d"),
            "coin_a": frame["coin_a"],
            "coin_b": frame["coin_b"],
            "pred": np.round(pred, 6),
        }
    ).to_csv(path, index=False)


def save_importance_plot(importance: pd.Series, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    importance.sort_values().plot.barh(ax=ax, color="#0E6B6B")
    ax.set_xlabel("Share of total gain")
    ax.set_title("XGBoost feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=TRAINING_DATA)
    parser.add_argument("--skip-xgb", action="store_true", help="run the baselines only")
    args = parser.parse_args()

    returns = read_simple_returns(args.data)
    frame = add_features(returns, build_samples(returns))
    part = {s: frame[frame["split"] == s].reset_index(drop=True) for s in SPLITS}
    print("samples:", {s: len(p) for s, p in part.items()}, flush=True)

    preds = {}
    train_mean = float(part["train"]["target"].mean())
    preds["mean"] = {s: np.full(len(part[s]), train_mean) for s in ("val", "test")}

    lookbacks = pd.DataFrame(
        [
            {
                "lookback_days": k,
                "val_mae": mae(part["val"]["target"], rolling_prediction(part["val"], k)),
                "test_mae": mae(part["test"]["target"], rolling_prediction(part["test"], k)),
            }
            for k in ROLLING_LOOKBACKS
        ]
    )
    best_lookback = int(lookbacks.loc[lookbacks["val_mae"].idxmin(), "lookback_days"])
    preds["rollcorr"] = {s: rolling_prediction(part[s], best_lookback) for s in ("val", "test")}
    preds["rollcorr30"] = {s: rolling_prediction(part[s], 30) for s in ("val", "test")}

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    lookbacks.to_csv(BASELINE_DIR / "rollcorr_lookbacks.csv", index=False)

    meta = {
        "sample_rules": "same as src/train.py; test = target window inside 2024",
        "samples": {s: int(len(p)) for s, p in part.items()},
        "train_mean_target": train_mean,
        "rollcorr_lookback_days": best_lookback,
    }
    if not args.skip_xgb:
        best, depths = train_xgb(part["train"], part["val"])
        depths.to_csv(BASELINE_DIR / "xgb_depths.csv", index=False)
        booster = best["booster"]
        preds["xgb"] = {s: predict_xgb(booster, part[s]) for s in ("val", "test")}
        XGB_PATH.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(XGB_PATH))
        gain = booster.get_score(importance_type="gain")
        importance = pd.Series({f: gain.get(f, 0.0) for f in XGB_FEATURES})
        importance = importance / importance.sum()
        importance.rename("importance").to_csv(BASELINE_DIR / "feature_importance.csv", index_label="feature")
        save_importance_plot(importance, BASELINE_DIR / "feature_importance.png")
        meta.update(
            {
                "xgb_features": XGB_FEATURES,
                "xgb_params": {k: v for k, v in XGB_PARAMS.items() if k != "n_estimators"},
                "xgb_max_depth": best["max_depth"],
                "xgb_n_trees": best["n_trees"],
            }
        )

    rows = []
    for name, pred in preds.items():
        for s in ("val", "test"):
            write_predictions(part[s], pred[s], PREDICTIONS_DIR / f"pred_{name}_{s}.csv")
        rows.append(
            {
                "method": name,
                "val_mae": mae(part["val"]["target"], pred["val"]),
                "test_mae": mae(part["test"]["target"], pred["test"]),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(BASELINE_DIR / "mae_summary.csv", index=False)
    meta["mae"] = summary.set_index("method").round(6).to_dict(orient="index")
    if not args.skip_xgb:
        XGB_META_PATH.write_text(json.dumps(meta, indent=2))
    (BASELINE_DIR / "run_info.json").write_text(json.dumps(meta, indent=2))

    print(f"chosen lookback: {best_lookback} days")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
