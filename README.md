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

## 1D CNN

The 1D CNN tests whether any gain of the recurrent models comes from recurrence itself. It gets the same input (30 or 60 days of simple returns for two assets) and is trained exactly like the recurrent models: the samples of `src/baselines.py`, the same input scaling, MSE loss, Adam at 0.001, batch size 1,024, both asset orders in every epoch, early stopping on validation MSE (patience 5), and the five seeds in `src/config.py`. Only the layer differs: it carries no state from one day to the next.

| Layer | Setting | Parameters |
|---|---|---|
| Input | 30 or 60 days × 2 assets | 0 |
| Conv1d + ReLU | 2 → 6 channels, kernel 3, dilation 1 | 42 |
| Conv1d + ReLU | 6 → 6 channels, kernel 3, dilation 2 | 114 |
| Conv1d + ReLU | 6 → 6 channels, kernel 3, dilation 4 | 114 |
| Mean over days | one value per channel | 0 |
| Linear | 6 → 1 | 7 |

Each output of the last convolution sees 15 days, and the mean covers the whole input window. The 277 parameters are close to the GRU (297) and the LSTM (393). Like the recurrent models, predictions average both asset orders and are clipped to [−1, 1].

| File | Content |
|---|---|
| `src/cnn_config.py` | Layer settings and output paths |
| `src/cnn_model.py` | `CNNModel` |
| `src/cnn_utils.py` | Input windows, saving predictions, and reading the CNN checkpoint |
| `src/cnn_train.py` | Training |
| `src/cnn_predict.py` | Validation and test predictions of every pair |
| `src/cnn_main.py` | Forecast for one pair, like `src/main.py` |

### Train

```sh
python -m src.cnn_train                        # both windows, all five seeds (about 6 minutes on a CPU)
python -m src.cnn_train --window 30 --seed 11  # one model
```

The weights from the epoch with the lowest validation error go to `checkpoints/cnn_weights.pt`. Models already in that file are kept, so models can be trained one at a time. `results/cnn/training_summary.csv` lists the best epoch and validation MSE of each model. The trained weights are in the repository, so this step can be skipped.

### Predict

```sh
python -m src.cnn_predict
```

It writes `results/predictions/pred_cnn{30,60}_{val,test}.csv` (the mean prediction of the five seeds, with the columns `date, coin_a, coin_b, pred`), one file per seed in `results/predictions/seeds/`, and the MAE of every model and seed in `results/cnn/mae_summary.csv`. With `--recurrent`, it also writes the RNN, GRU and LSTM files from `checkpoints/recurrent_weights.pt` and adds them to the summary.

To forecast one pair, as with `demo.py`:

```sh
python -m src.cnn_main --input demo/sample_returns.csv
```

The result goes to `results/cnn_demo_predictions.csv`.

### Results

Mean absolute error, averaged over the five seeds, on the same samples as the baselines:

| Model | Window | Validation (2023) | Test (2024) |
|---|---|---|---|
| RNN | 30 / 60 | 0.154 / 0.154 | 0.192 / 0.192 |
| GRU | 30 / 60 | 0.152 / 0.151 | 0.190 / 0.189 |
| LSTM | 30 / 60 | 0.153 / 0.153 | 0.191 / 0.191 |
| 1D CNN | 30 / 60 | 0.153 / 0.153 | 0.190 / 0.190 |

The CNN is as accurate as the recurrent models. The differences between models are smaller than the spread across seeds (the CNN's test MAE ranges from 0.186 to 0.197 across runs), so recurrence itself adds little.

## Portfolio evaluation

`src/portfolio_eval.py` scores any prediction file in `results/predictions` and checks whether better correlation forecasts give lower portfolio risk.

1. **Forecast error**: MAE against the targets of `build_samples`, so the MAE of a baseline file equals `results/baselines/mae_summary.csv`.
2. **Portfolios**: every 20 days from the first day of the split (18 periods in 2024), among the assets with a prediction that day, choose the five with the lowest average predicted pairwise correlation (greedy), hold them with equal weights for the next 20 days, and measure with the realized simple returns:
   - realized volatility: standard deviation of daily portfolio returns × √365
   - diversification ratio: weighted mean of the assets' volatilities ÷ portfolio volatility (1 means no diversification; higher is better)
   - realized correlation: mean realized pairwise correlation of the chosen assets

Two references use the same days: `oracle` chooses with the true future correlations (the best these forecasts could do with this rule), and `all coins` holds every asset with equal weights.

### Run

The repository has the prediction files of the baselines and the CNN. Write the RNN, GRU and LSTM files first, then evaluate:

```sh
python -m src.export_predictions          # RNN, GRU, LSTM from checkpoints/recurrent_weights.pt, mean of five seeds
python -m src.portfolio_eval              # every pred_*_test.csv in results/predictions
python -m src.portfolio_eval --split val  # the 2023 validation year
```

`export_predictions` writes `results/predictions/pred_{rnn,gru,lstm}{30,60}_{val,test}.csv`; with `--model`, `--window` and `--seed`, it writes one model and one seed instead. `portfolio_eval` takes a few seconds and writes to `results/portfolio/`:

- `summary_{split}.csv`: one row per method, with MAE, realized volatility, diversification ratio and realized correlation
- `periods_{split}.csv`: one row per method and holding period, with the chosen assets
- `portfolio_{split}.png`: realized volatility and diversification ratio over time

Any model can be added: save its predictions as `results/predictions/pred_<name>_{val,test}.csv` with the columns `date, coin_a, coin_b, pred`, including every pair that has a prediction on a day. To score only some files, pass them with `--files`. `--assets` and `--holding` change the number of assets and the holding period.

### Settings

- Weights are equal and rebalanced daily. An asset that stops trading during a holding period (MATICUSDT after 2024-09-10) is held as cash.
- A pair without a prediction counts as fully correlated, so it is avoided.
- `mean` predicts the same value for every pair, so ties decide its portfolio: it always holds the first five assets in alphabetical order (ADA, ATOM, AVAX, BNB, BTC). Its portfolio results do not reflect correlation forecasts.
- Results are before trading costs.

### Results

Test year 2024 (18 holding periods). MAE here is that of the mean prediction of the five seeds, so it differs slightly from the per-seed average above.

| Method | MAE | Realized volatility | Diversification ratio | Realized correlation |
|---|---|---|---|---|
| oracle | – | 59.7% | 1.46 | 0.31 |
| rollcorr30 | 0.206 | 60.5% | 1.30 | 0.44 |
| mean | 0.199 | 61.0% | 1.17 | 0.67 |
| rollcorr (k = 180) | 0.191 | 61.8% | 1.28 | 0.48 |
| all coins | – | 64.8% | 1.26 | 0.64 |
| xgb | 0.184 | 65.5% | 1.31 | 0.46 |
| GRU 60 | 0.188 | 66.4% | 1.31 | 0.46 |
| GRU 30 | 0.190 | 68.2% | 1.24 | 0.53 |
| 1D CNN 60 | 0.189 | 68.5% | 1.28 | 0.50 |
| 1D CNN 30 | 0.190 | 68.7% | 1.29 | 0.48 |
| LSTM 30 / 60 | 0.191 | 68.9% | 1.22 | 0.57 |
| RNN 30 / 60 | 0.191 | 71.1% | 1.22 | 0.56 |

The learned forecasts chose assets that moved together less than the whole market (realized correlation 0.46–0.57 vs 0.64), but their portfolios were no less volatile than holding all coins, because the chosen assets were individually more volatile. Lower forecast error did not give lower portfolio risk.
