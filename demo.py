import argparse
import json
import os
import subprocess
import sys

# PyTorch and XGBoost each ship their own OpenMP library. On Apple-silicon Macs,
# using both in one process can crash with a segmentation fault. Loading XGBoost
# first and using one OpenMP thread avoids the clash; the demo is small, so speed
# is unaffected.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import xgboost  # noqa: F401,E402

import numpy as np
import pandas as pd
import torch

from src.baselines import (
    BASELINE_DIR,
    ROLLING_LOOKBACKS,
    XGB_FEATURES,
    XGB_META_PATH,
    add_features,
    build_samples,
    load_xgb,
    mae,
    predict_xgb,
    read_simple_returns,
    rolling_prediction,
    save_importance_plot,
    write_predictions,
)
from src.cnn_config import CNN_DEMO_OUTPUT, CNN_RESULTS_DIR, PREDICTIONS_DIR
from src.cnn_predict import SPLITS, predict_all
from src.cnn_utils import cnn_forecaster_from_checkpoint, read_cnn_checkpoint
from src.config import DEMO_INPUT, DEMO_OUTPUT, HORIZON_DAYS, PACKAGE_ROOT, SEEDS, TRAINING_DATA, WINDOWS
from src.model import MODEL_CLASSES
from src.utils import forecaster_from_checkpoint, read_checkpoint, read_daily_csv


def read_tuning_results() -> pd.DataFrame:
    tuning = pd.read_csv(PACKAGE_ROOT / "data" / "networks_selection.csv")
    keys = ["network", "hidden", "learning_rate", "scaling", "seed"]
    expected = pd.MultiIndex.from_product([
        ["rnn", "gru", "lstm", "lstm_long"], [8, 16, 32],
        [0.001, 0.003], ["train", "window"], [1],
    ])
    if (
        list(tuning.columns) != [*keys, "val_mse", "best_epoch", "epochs", "chosen"]
        or len(tuning) != len(expected)
        or tuning.duplicated(keys).any()
        or set(pd.MultiIndex.from_frame(tuning[keys])) != set(expected)
        or tuning["chosen"].dtype != bool
        or not np.isfinite(tuning[["val_mse", "best_epoch", "epochs"]].to_numpy(dtype=float)).all()
        or not (tuning["val_mse"] > 0).all()
        or not (tuning["best_epoch"] >= 1).all()
        or not (tuning["epochs"] >= tuning["best_epoch"]).all()
        or not tuning[["best_epoch", "epochs"]].eq(
            tuning[["best_epoch", "epochs"]].astype(int)
        ).all().all()
    ):
        raise ValueError("Expected all 48 original recurrent tuning configurations.")
    minimum = tuning.groupby("network")["val_mse"].transform("min")
    chosen = tuning["chosen"]
    if (
        tuning.groupby("network")["chosen"].sum().ne(1).any()
        or not tuning.loc[chosen, "val_mse"].eq(minimum[chosen]).all()
    ):
        raise ValueError("Each tuning selection must be its network's validation minimum.")
    return tuning


def sample_predictions(recurrent, cnn, booster, metadata, returns) -> None:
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

    for model in MODEL_CLASSES:
        for window in WINDOWS:
            forecast = forecaster_from_checkpoint(recurrent, model, window, seed)
            record(model, window, forecast.predict(values)[0], seed)

    for window in WINDOWS:
        forecast = cnn_forecaster_from_checkpoint(cnn, window, seed)
        record("cnn", window, forecast.predict(values)[0], seed)

    history = returns.loc[:as_of]
    pair = pd.DataFrame(
        {"date": [as_of], "coin_a": [inputs.columns[0]], "coin_b": [inputs.columns[1]]}
    )
    features = add_features(history, pair)
    lookback = metadata["rollcorr_lookback_days"]
    record("mean", "", metadata["train_mean_target"])
    record("rollcorr30", 30, rolling_prediction(features, 30)[0])
    record("rollcorr", lookback, rolling_prediction(features, lookback)[0])
    record("xgb", "", predict_xgb(booster, features)[0])

    predictions = pd.DataFrame(rows)
    if (
        not np.isfinite(predictions["predicted_correlation"]).all()
        or not predictions["predicted_correlation"].between(-1, 1).all()
    ):
        raise ValueError("Invalid sample predictions.")
    DEMO_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(DEMO_OUTPUT, index=False, float_format="%.9f")
    predictions.loc[predictions["model"] == "cnn"].to_csv(
        CNN_DEMO_OUTPUT, index=False, float_format="%.9f"
    )
    print(predictions[["model", "window_days", "predicted_correlation"]].to_string(index=False))
    print(f"Saved {len(predictions)} forecasts to {DEMO_OUTPUT}")


def baseline_predictions(parts, booster, metadata) -> None:
    predictions = {
        "mean": {s: np.full(len(parts[s]), metadata["train_mean_target"]) for s in SPLITS},
        "rollcorr": {
            s: rolling_prediction(parts[s], metadata["rollcorr_lookback_days"]) for s in SPLITS
        },
        "rollcorr30": {s: rolling_prediction(parts[s], 30) for s in SPLITS},
        "xgb": {s: predict_xgb(booster, parts[s]) for s in SPLITS},
    }
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, values in predictions.items():
        for split in SPLITS:
            write_predictions(
                parts[split], values[split], PREDICTIONS_DIR / f"pred_{method}_{split}.csv"
            )
        rows.append({
            "method": method,
            **{f"{s}_mae": mae(parts[s]["target"], values[s]) for s in SPLITS},
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(BASELINE_DIR / "mae_summary.csv", index=False)
    pd.DataFrame([
        {
            "lookback_days": lookback,
            **{
                f"{s}_mae": mae(parts[s]["target"], rolling_prediction(parts[s], lookback))
                for s in SPLITS
            },
        }
        for lookback in ROLLING_LOOKBACKS
    ]).to_csv(BASELINE_DIR / "rollcorr_lookbacks.csv", index=False)
    gain = booster.get_score(importance_type="gain")
    importance = pd.Series({feature: gain.get(feature, 0.0) for feature in XGB_FEATURES})
    importance /= importance.sum()
    importance.rename("importance").to_csv(
        BASELINE_DIR / "feature_importance.csv", index_label="feature"
    )
    save_importance_plot(importance, BASELINE_DIR / "feature_importance.png")
    run_info = {**metadata, "mae": summary.set_index("method").round(6).to_dict(orient="index")}
    (BASELINE_DIR / "run_info.json").write_text(json.dumps(run_info, indent=2))


def prediction_files(parts, methods) -> dict:
    keys = ["date", "coin_a", "coin_b"]
    files = {}
    for split in SPLITS:
        files[split] = sorted(PREDICTIONS_DIR / f"pred_{name}_{split}.csv" for name in methods)
        for path in files[split]:
            frame = pd.read_csv(path, parse_dates=["date"])
            if (
                list(frame.columns) != [*keys, "pred"]
                or not frame[keys].equals(parts[split][keys])
                or not np.isfinite(frame["pred"]).all()
                or not frame["pred"].between(-1, 1).all()
            ):
                raise ValueError(f"Incomplete or invalid predictions: {path.name}")
    return files


def plot_recurrent_mae(summary: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = summary[
        summary["model"].isin(MODEL_CLASSES)
        & summary["seed"].astype(str).isin(map(str, SEEDS))
    ]
    grouped = runs.groupby(["model", "window"])["test_mae"].agg(["mean", "count"])
    values = grouped["mean"].unstack("window").reindex(index=MODEL_CLASSES, columns=WINDOWS)
    if (
        not grouped["count"].eq(len(SEEDS)).all()
        or not np.isfinite(values.to_numpy()).all()
    ):
        raise ValueError("Expected five test MAEs for each recurrent model and window.")
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 16,
        "text.color": "#1D2731",
        "axes.labelcolor": "#1D2731",
        "axes.edgecolor": "#1D2731",
        "xtick.color": "#1D2731",
        "ytick.color": "#1D2731",
    }):
        fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
        for window, offset, color in zip(WINDOWS, (-0.2, 0.2), ("#9C8E74", "#26445E")):
            bars = ax.bar(
                np.arange(len(values)) + offset, values[window], width=0.38,
                color=color, edgecolor="white", label=f"{window}-day input",
            )
            labels = ax.bar_label(bars, fmt="%.5f", padding=5)
            labels[1].set(fontweight="bold", color="#26445E")
        ax.set_xticks(np.arange(len(values)), [name.upper() for name in values.index])
        ax.get_xticklabels()[1].set(fontweight="bold", color="#26445E")
        ax.set_xlabel("Model architecture", fontweight="bold")
        ax.set_ylabel("Test MAE", fontweight="bold")
        ax.set_ylim(0.188, 0.1923)
        ax.set_yticks(np.arange(0.188, 0.1921, 0.001))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(DEMO_OUTPUT.parent / "recurrent_mae.png", dpi=200)
        plt.close(fig)


def plot_slide_results(summary: pd.DataFrame, returns: pd.DataFrame, turnover: pd.Series,
                       lookback: int, tuning: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    output = DEMO_OUTPUT.parent
    tan, navy, blue = "#9C8E74", "#26445E", "#7C93A8"
    runs = summary[summary["seed"].astype(str).isin(map(str, SEEDS))]
    means = runs.groupby(["model", "window"])[["test_mae", "test_rmse"]].mean()
    delta = (
        means.xs(60, level="window") - means.xs(30, level="window")
    ).reindex(MODEL_CLASSES).rename(columns={"test_mae": "delta_mae", "test_rmse": "delta_rmse"})
    delta.to_csv(output / "recurrent_ablation.csv", index_label="model", float_format="%.12f")
    baselines = pd.read_csv(BASELINE_DIR / "mae_summary.csv")
    lookbacks = pd.read_csv(BASELINE_DIR / "rollcorr_lookbacks.csv")
    importance = pd.read_csv(BASELINE_DIR / "feature_importance.csv").set_index("feature")["importance"]

    def save(fig, relative):
        fig.tight_layout()
        fig.savefig(output / relative, dpi=200, facecolor="white")
        plt.close(fig)

    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 13,
        "text.color": "#1D2731",
        "axes.labelcolor": "#1D2731",
        "axes.edgecolor": "#1D2731",
        "xtick.color": "#1D2731",
        "ytick.color": "#1D2731",
    }):
        setups = {"rnn": "RNN (30d)", "gru": "GRU (30d)",
                  "lstm": "LSTM (30d)", "lstm_long": "LSTM (60d)"}
        widths = tuning.groupby(["network", "hidden"])["val_mse"].min().unstack("hidden")
        widths = widths.reindex(index=setups, columns=[8, 16, 32])
        fig, ax = plt.subplots(figsize=(9.5, 5.05))
        palette = LinearSegmentedColormap.from_list("validation", [navy, "#627B91", "#F2EFE9"])
        heatmap = ax.imshow(widths, cmap=palette, vmin=0.0364, vmax=0.0379, aspect="auto")
        ax.set_xticks(np.arange(3), widths.columns, fontsize=20)
        ax.set_yticks(np.arange(4), setups.values(), fontsize=19)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel("Hidden units", fontweight="bold", fontsize=22, labelpad=12)
        ax.set_ylabel("Model setup", fontweight="bold", fontsize=20)
        ax.get_xticklabels()[0].set(fontweight="bold", color=navy)
        ax.tick_params(length=0, pad=8)
        ax.spines[:].set_visible(False)
        for (row, column), value in np.ndenumerate(widths.to_numpy()):
            ax.text(column, row, f"{value:.5f}", ha="center", va="center", fontsize=19,
                    color="#222222" if heatmap.norm(value) > 0.7 else "white",
                    fontweight="bold" if column == 0 else "normal")
        colorbar = fig.colorbar(heatmap, ax=ax, shrink=0.95, pad=0.04,
                               ticks=[0.0365, 0.0370, 0.0375])
        colorbar.set_label("2023 validation MSE", fontweight="bold", fontsize=18)
        colorbar.ax.tick_params(length=0, labelsize=16)
        colorbar.outline.set_visible(False)
        save(fig, "tuning_validation_mse.png")

        increase = widths.div(widths[8], axis=0).sub(1).mul(100)
        fig, ax = plt.subplots(figsize=(10.1, 5.25))
        for hidden, offset, color in ((16, -0.18, tan), (32, 0.18, navy)):
            bars = ax.barh(np.arange(4) + offset, increase[hidden], height=0.29,
                           color=color, label=f"{hidden} units")
            ax.bar_label(bars, labels=[f"{value:+.2f}%" for value in increase[hidden]],
                         padding=6, fontsize=18, fontweight="bold")
        ax.set_yticks(np.arange(4), setups.values(), fontsize=19)
        ax.invert_yaxis()
        ax.set_xlim(0, 2.1)
        ax.set_xticks(np.arange(0, 2.1, 0.5),
                      [f"{value:.1f}%" for value in np.arange(0, 2.1, 0.5)], fontsize=18)
        ax.set_xlabel("Validation MSE increase vs. 8 units", fontweight="bold", fontsize=20)
        ax.set_ylabel("Model setup", fontweight="bold", fontsize=20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                  ncol=2, frameon=False, fontsize=19)
        save(fig, "tuning_width_comparison.png")

        corr = returns.loc["2024"].corr()
        fig, ax = plt.subplots(figsize=(8.8, 7.4))
        palette = LinearSegmentedColormap.from_list("correlation", ["#F2EFE9", tan, navy])
        heatmap = ax.imshow(corr, cmap=palette, vmin=0, vmax=1)
        names = [name.removesuffix("USDT") for name in corr.columns]
        ax.set_xticks(np.arange(len(names)), names, rotation=90, fontsize=10)
        ax.set_yticks(np.arange(len(names)), names, fontsize=10)
        ax.tick_params(length=0)
        ax.set_title("2024 daily-return correlations")
        fig.colorbar(heatmap, ax=ax, label="Pearson correlation", shrink=0.85)
        save(fig, "correlation_2024.png")

        volumes = turnover.sort_values(ascending=False) / 1_000_000
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        ax.scatter(volumes, np.arange(len(volumes)), color=navy, s=45)
        for y, (symbol, value) in enumerate(volumes.items()):
            ax.annotate(f"{value:,.1f}", (value, y), xytext=(6, 0),
                        textcoords="offset points", va="center",
                        fontweight="bold" if symbol in ("BTCUSDT", "ETHUSDT") else "normal")
        ax.set_yticks(np.arange(len(volumes)),
                      [name.removesuffix("USDT") for name in volumes.index])
        for label, symbol in zip(ax.get_yticklabels(), volumes.index):
            if symbol in ("BTCUSDT", "ETHUSDT"):
                label.set(fontweight="bold", color=navy)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ticks = [25, 50, 100, 250, 500, 1000, 2500]
        ax.set_xticks(ticks, [f"{tick:,}" for tick in ticks])
        ax.set_xlim(20, 4500)
        ax.minorticks_off()
        ax.set_xlabel("2022 median daily turnover\n(million USDT, log scale)", fontweight="bold")
        ax.set_ylabel("Coin", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        save(fig, "selected_coins_2022_turnover.png")

        fig, ax = plt.subplots(figsize=(9.4, 2.7))
        ax.axis("off")
        table = ax.table(
            cellText=[[model.upper(), f"{row.delta_mae:+.6f}", f"{row.delta_rmse:+.6f}"]
                      for model, row in delta.iterrows()],
            colLabels=["Model", "Change in test MAE", "Change in test RMSE"],
            cellLoc="center", loc="center", colWidths=[0.2, 0.4, 0.4],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(16)
        table.scale(1, 2)
        for (row, column), cell in table.get_celld().items():
            cell.set_edgecolor("#C7C4BD")
            if row == 0 or row == 2:
                cell.get_text().set_fontweight("bold")
                cell.get_text().set_color(navy)
        ax.set_title("60-day minus 30-day input; mean of five runs", pad=12)
        save(fig, "recurrent_ablation.png")

        cnn = means.loc["cnn", "test_mae"].reindex(WINDOWS)
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for x, (window, value), color in zip((-0.2, 0.2), cnn.items(), (tan, navy)):
            bars = ax.bar(x, value, width=0.36, color=color, label=f"{window}-day input")
            ax.bar_label(bars, fmt="%.5f", padding=5)
        ax.set_xticks([0], ["1D CNN"])
        ax.set_ylabel("Test MAE", fontweight="bold")
        ax.set_ylim(0.188, 0.192)
        ax.set_yticks(np.arange(0.188, 0.1921, 0.001))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
        save(fig, "cnn_mae.png")

        fig, ax = plt.subplots(figsize=(10.5, 5))
        for split, offset, color, label in (
            ("val", -0.2, tan, "2023 validation"), ("test", 0.2, navy, "2024 test")
        ):
            bars = ax.bar(np.arange(len(lookbacks)) + offset, lookbacks[f"{split}_mae"],
                          width=0.38, color=color, label=label)
            ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
        ax.set_xticks(np.arange(len(lookbacks)), lookbacks["lookback_days"])
        ax.set_xlabel("Lookback window (days)", fontweight="bold")
        ax.set_ylabel("MAE", fontweight="bold")
        ax.set_ylim(0.12, 0.225)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False)
        save(fig, "baselines/rollcorr_lookbacks.png")

        labels = {"mean": "Training mean", "rollcorr": f"Rolling {lookback}d",
                  "rollcorr30": "Rolling 30d", "xgb": "XGBoost"}
        comparisons = [(labels[row.method], row.test_mae, tan) for row in baselines.itertuples()]
        comparisons += [(f"{model.upper()} {window}d", row.test_mae, blue if model == "cnn" else navy)
                        for (model, window), row in means.iterrows()]
        comparisons.sort(key=lambda item: item[1])
        fig, ax = plt.subplots(figsize=(10, 6.5))
        bars = ax.barh([item[0] for item in comparisons], [item[1] for item in comparisons],
                       color=[item[2] for item in comparisons], height=0.65)
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.5f", padding=5)
        ax.set_xlabel("2024 test MAE", fontweight="bold")
        ax.set_xlim(0, max(item[1] for item in comparisons) * 1.16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.legend(handles=[Patch(color=tan, label="Baselines and XGBoost"),
                           Patch(color=navy, label="Recurrent models"),
                           Patch(color=blue, label="1D CNN")],
                  loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
        save(fig, "test_mae_comparison.png")

        importance = importance.sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(importance.index, importance, color=navy)
        ax.bar_label(bars, fmt="%.4f", padding=5)
        ax.set_xlim(0, importance.max() * 1.2)
        ax.set_xlabel("Share of total gain", fontweight="bold")
        ax.set_title("XGBoost feature importance")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        save(fig, "baselines/feature_importance.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce saved-model predictions, metrics, and figures."
    )
    parser.parse_args()
    torch.set_num_threads(1)
    try:
        recurrent = read_checkpoint()
        cnn = read_cnn_checkpoint()
        booster = load_xgb()
        metadata = json.loads(XGB_META_PATH.read_text())
        models = {"cnn": (cnn, cnn_forecaster_from_checkpoint)}
        for architecture in MODEL_CLASSES:
            models[architecture] = (
                recurrent,
                lambda bundle, window, seed, a=architecture: forecaster_from_checkpoint(
                    bundle, a, window, seed
                ),
            )
        for name, (bundle, loader) in models.items():
            if (
                bundle["horizon_days"] != HORIZON_DAYS
                or not np.isfinite(bundle["training_scale"])
                or bundle["training_scale"] <= 0
            ):
                raise ValueError(f"Invalid checkpoint settings for {name}.")
            for window in WINDOWS:
                for seed in SEEDS:
                    model = loader(bundle, window, seed).model
                    if not all(torch.isfinite(value).all() for value in model.state_dict().values()):
                        raise ValueError(f"Non-finite weights in {name}_{window}_seed{seed}.")
        if (
            metadata["xgb_features"] != XGB_FEATURES
            or booster.feature_names != XGB_FEATURES
            or booster.num_boosted_rounds() != metadata["xgb_n_trees"]
            or not -1 <= metadata["train_mean_target"] <= 1
            or metadata["rollcorr_lookback_days"] not in ROLLING_LOOKBACKS
        ):
            raise ValueError("XGBoost checkpoint and metadata do not match the demo.")
        returns = read_simple_returns(TRAINING_DATA)
        turnover = pd.read_csv(
            PACKAGE_ROOT / "data" / "core_turnover_2022.csv", index_col="symbol"
        )["median_daily_quote_volume_2022"]
        if (
            not turnover.index.is_unique
            or set(turnover.index) != set(returns.columns)
            or not np.isfinite(turnover).all()
            or not (turnover > 0).all()
        ):
            raise ValueError("Expected positive 2022 turnover for each input asset.")
        tuning = read_tuning_results()
        samples = build_samples(returns)
        if samples["split"].value_counts().to_dict() != metadata["samples"]:
            raise ValueError("Input sample counts do not match the saved models.")
        frame = add_features(returns, samples)
        parts = {s: frame[frame["split"] == s].reset_index(drop=True) for s in SPLITS}
        columns = ["window_days", "seed", "val_mse", "best_epoch", "epochs"]
        training = pd.DataFrame(cnn["models"].values())[columns].sort_values(["window_days", "seed"])
        print("Validated 30 recurrent models, 10 CNN models, and XGBoost.", flush=True)
        sample_predictions(recurrent, cnn, booster, metadata, returns)
        rows = []
        for name, (bundle, loader) in models.items():
            rows += predict_all(
                returns, parts, name, bundle, loader, WINDOWS, save_seeds=(name == "cnn")
            )
        summary = pd.DataFrame(rows)
        if (
            len(summary) != len(models) * len(WINDOWS) * (len(SEEDS) + 1)
            or summary.duplicated(["model", "window", "seed"]).any()
            or not np.isfinite(summary[["val_mae", "test_mae", "val_rmse", "test_rmse"]]).all().all()
        ):
            raise ValueError("Incomplete or invalid neural metrics.")
        CNN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        summary.to_csv(CNN_RESULTS_DIR / "mae_summary.csv", index=False)
        training.to_csv(CNN_RESULTS_DIR / "training_summary.csv", index=False)
        plot_recurrent_mae(summary)
        baseline_predictions(parts, booster, metadata)
        (DEMO_OUTPUT.parent / "networks_selection.csv").write_bytes(
            (PACKAGE_ROOT / "data" / "networks_selection.csv").read_bytes()
        )
        plot_slide_results(summary, returns, turnover, metadata["rollcorr_lookback_days"], tuning)
        methods = ["mean", "rollcorr", "rollcorr30", "xgb"]
        methods += [f"{name}{window}" for name in models for window in WINDOWS]
        files = prediction_files(parts, methods)
        for split in SPLITS:
            subprocess.run(
                [sys.executable, "-m", "src.portfolio_eval", "--split", split,
                 "--files", *map(str, files[split])],
                cwd=PACKAGE_ROOT,
                check=True,
            )
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print("Saved 24 prediction CSVs, complete metrics, and 12 figures to results/.")


if __name__ == "__main__":
    main()
