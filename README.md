# Recurrent models

RNN, GRU, and LSTM predict the Pearson correlation of two assets over the next 20 days using 30 or 60 days of daily returns.

## Setup

Use Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the demo

```sh
python demo.py
```

The demo runs all six model and window combinations and writes `results/demo_predictions.csv`. The pretrained weights are in `checkpoints/recurrent_weights.pt`. [Download the weights from Google Drive](https://drive.google.com/file/d/1O2H6ACc4bj6ejieY2Goq4yB69Wuv0Hgu/view?usp=drive_link).

To use a downloaded checkpoint, pass its path with `--checkpoint`.

```sh
python demo.py --checkpoint /path/to/weights.pt
```

## Data

- `data/core_log_returns.csv` contains daily log returns for 20 assets from 2019 through 2024. Training uses data through 2022, validation uses 2023, and testing uses 2024. The returns come from [Binance daily closing prices](https://data.binance.vision/).
- `demo/sample_returns.csv` contains 60 days of simple returns for BTCUSDT and ETHUSDT. To use another pair, pass a CSV with a `date` column and two columns of simple daily returns with `--input`.

## Train a model

```sh
python -m src.train --model rnn --window 30 --seed 11
```

The script saves the weights from the epoch with the lowest validation error. Choose `rnn`, `gru`, or `lstm` and a window of 30 or 60 days.

## Baselines and XGBoost

`src/baselines.py` builds the comparison methods for the recurrent models. It uses the same samples as `src/train.py` (simple returns, both assets moving over the past 30 and 60 days, target = correlation over the next 20 days, split by where the target window falls). The test split applies the same rule to 2024.

| Method | What it predicts |
|---|---|
| `mean` | The average training target for every sample |
| `rollcorr` | The pair's correlation over the past *k* days, with *k* chosen on validation from 20, 30, 60, 90, 120, 180 and 250 |
| `rollcorr30` | The pair's correlation over the past 30 days, the same input length as the recurrent models |
| `xgb` | XGBoost on features computed from data up to day *t* only: the pair's correlation over the past 10, 30, 60, 90 and 180 days, each asset's 30-day volatility, each asset's 30-day correlation with BTC, and BTC's 30-day volatility |

Run it from the repository root:

```sh
python -m src.baselines
```

It takes about a minute and writes:

- `results/predictions/pred_{mean,rollcorr,rollcorr30,xgb}_{val,test}.csv`, with the columns `date, coin_a, coin_b, pred` (`date` is the last input day)
- `results/baselines/mae_summary.csv`, plus the lookback and tree-depth searches and the feature importance
- `checkpoints/xgb_model.json`, the trained XGBoost model, and `checkpoints/xgb_model_meta.json` with its settings

To reuse the trained XGBoost model without retraining:

```python
from src.baselines import add_features, build_samples, load_xgb, predict_xgb, read_simple_returns

returns = read_simple_returns("data/core_log_returns.csv")
samples = add_features(returns, build_samples(returns))
pred = predict_xgb(load_xgb("checkpoints/xgb_model.json"), samples)
```

### Settings

- Rolling correlation: the lookback with the lowest validation MAE is kept. When a long window has a gap, the 30-day value is used instead (this happens only in the training years).
- XGBoost: squared-error loss, learning rate 0.05, row and column subsampling 0.8, up to 1,000 trees with early stopping on validation MAE (patience 50), and maximum depth chosen on validation from 3 to 6. Only the trees up to the best round are saved. Predictions are clipped to [−1, 1].
- Features with lookbacks longer than 30 days can read data from before the start of the validation or test year. That data is in the past, so nothing leaks from the future.

### Results

Mean absolute error of the predicted correlation:

| Method | Validation (2023) | Test (2024) |
|---|---|---|
| mean | 0.163 | 0.199 |
| rollcorr30 | 0.174 | 0.206 |
| rollcorr (k = 180) | 0.147 | 0.191 |
| xgb | 0.143 | 0.184 |
