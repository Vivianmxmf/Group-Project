# Cryptocurrency Portfolio Diversification

Compare RNN, GRU, LSTM, 1D CNN, XGBoost, and historical baselines for forecasting the next 20 days' pairwise cryptocurrency correlations. Use the forecasts to greedily select five assets with low predicted correlation and evaluate their equally weighted portfolios.

[Presentation](https://docs.google.com/presentation/d/1JVUHaGySrXPS-UAp_LJrxfnx6t8M8rCQ0tezSFysGb8/edit?usp=sharing)

## Setup

Use Python 3.11 or 3.12. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Demo

```sh
python demo.py
```

Loads saved weights and reads `demo/sample_returns.csv` (BTC/ETH). Prints 12 forecasts and saves `results/demo_predictions.csv`: six RNN/GRU/LSTM forecasts, two CNN forecasts, XGBoost, the training mean, and 30/180-day rolling correlations. Neural models use seed 11. XGBoost and rolling 180 also read earlier history from `data/`, ending on the same input date. Outputs are correlations in [-1, 1] for December 12–31, 2023; this demonstrates inference, not test-set performance.

Expected output (values rounded; the CSV keeps nine decimals):

```text
     model window_days  predicted_correlation
       rnn          30               0.671624
       rnn          60               0.671624
       gru          30               0.674741
       gru          60               0.675816
      lstm          30               0.680529
      lstm          60               0.680931
       cnn          30               0.701329
       cnn          60               0.608345
      mean                           0.628712
rollcorr30          30               0.791164
  rollcorr         180               0.784150
       xgb                           0.719608
Saved 12 forecasts to results/demo_predictions.csv
```

The last digits can differ slightly between machines. The 30- and 60-day RNNs give the same value: a single-layer RNN barely retains inputs older than about 30 days (vanishing gradients), so the extra history does not reach its output. The GRU and LSTM do use it.

Pretrained files are included in `checkpoints/`. All four are also in a shared [Google Drive folder](https://drive.google.com/drive/folders/1eH_jqCib3itHxzlo2RKH-dJgK9Swa9BG). Direct downloads from GitHub: [recurrent_weights.pt](https://raw.githubusercontent.com/Vivianmxmf/Group-Project/main/checkpoints/recurrent_weights.pt), [cnn_weights.pt](https://raw.githubusercontent.com/Vivianmxmf/Group-Project/main/checkpoints/cnn_weights.pt), [xgb_model.json](https://raw.githubusercontent.com/Vivianmxmf/Group-Project/main/checkpoints/xgb_model.json), [xgb_model_meta.json](https://raw.githubusercontent.com/Vivianmxmf/Group-Project/main/checkpoints/xgb_model_meta.json). Save downloads under these names in `checkpoints/`.

For custom recurrent inputs or checkpoints, use `python src/main.py --input path/to/returns.csv --checkpoint path/to/weights.pt`.

## Files and data

| Location | Contents |
|---|---|
| `src/` | Inference (`main.py`), models, helpers, configuration, training, and evaluation |
| `data/` | Daily log returns for 20 Binance USDT assets, 2019–2024 |
| `checkpoints/` | 30 recurrent models, 10 CNN models, XGBoost and metadata |
| `demo/` | 60 days of BTC/ETH simple returns |
| `results/` | Predictions, MAE tables, feature importance, portfolio tables/figures |

Log returns are converted to simple returns. Training targets end by December 2022; validation targets lie within 2023 and test targets within 2024. Incomplete input/target windows are excluded. Neural scaling uses training data; settings use validation data.

## Results

Test set: 63,802 pair-days in 2024 (same samples for every method). Mean absolute error of the predicted 20-day correlation:

| Method | Test MAE, mean of five runs | Test MAE, five-run average forecast |
|---|---|---|
| XGBoost | 0.1839 | 0.1839 |
| GRU, 60 days | 0.1887 | 0.1877 |
| 1D CNN, 60 days | 0.1895 | 0.1888 |
| 1D CNN, 30 days | 0.1899 | 0.1895 |
| GRU, 30 days | 0.1901 | 0.1899 |
| Rolling correlation, 180 days | 0.1907 | 0.1907 |
| LSTM, 30 / 60 days | 0.1909 | 0.1906 |
| RNN, 30 / 60 days | 0.1917 | 0.1914 |
| Training mean | 0.1989 | 0.1989 |
| Rolling correlation, 30 days | 0.2056 | 0.2056 |

Baselines and XGBoost are single deterministic runs, so both columns match. Portfolio results use the five-run average forecasts (`results/portfolio/summary_test.csv`).

Portfolios, 2024 (five coins every 20 days, 18 periods):

- Portfolios picked by the learned models had annualized volatility of 65–71%, against 65% for holding all 20 coins. Rolling-correlation picks reached 60–62%, and picking with perfect knowledge of future correlations reached 60%.
- The picked coins moved together less (realized correlation 0.46–0.57 against 0.64 for all coins), so the diversification ratio rose to at most 1.31 (all coins: 1.26). Each picked coin was more volatile on its own, which offset the gain.
- The training-mean forecast is the same for every pair, so its portfolio is a fixed basket (ADA, ATOM, AVAX, BNB, BTC) rather than a forecast-based choice.

Takeaways: longer history mattered more than recurrence, and better correlation forecasts alone did not lower portfolio risk, because each coin's own volatility matters too.

## Reproduce

Export all saved neural forecasts, then evaluate them alongside the included baselines:

```sh
python -m src.cnn_predict --recurrent
python -m src.portfolio_eval
python -m src.portfolio_eval --split val
```

Outputs go to `results/predictions/`, `results/cnn/`, and `results/portfolio/`. Neural portfolio forecasts average five seeds. Portfolios select five coins every 20 days and reset equal weights daily. Metrics: MAE, annualized volatility, diversification ratio, and realized correlation. Missing holding-period returns are treated as cash; trading costs are excluded.

To retrain:

```sh
python -m src.train --model rnn --window 30 --seed 11
python -m src.cnn_train
python -m src.baselines
```

For recurrent models, repeat with `rnn/gru/lstm`, windows 30/60, and seeds 11/22/33/44/55. Retraining writes `results/retrained_*.pt`; use `src/main.py --checkpoint` to load a retrained file. The reproduction commands above use the bundled weights. Shared settings in `src/config.py`: MSE, Adam 0.001, batch 1024, maximum 50 epochs, patience 5, both asset orders. Recurrent models use one layer and 8 hidden units. CNN uses three convolutions, 6 channels, kernel 3, dilations 1/2/4, and mean pooling (`src/cnn_config.py`).

XGBoost: 10 historical correlation/volatility features, learning rate 0.05, row/column sampling 0.8, maximum 1,000 trees, validation MAE patience 50, seed 0. Validation selects depth from 3–6 (saved: depth 3, 46 trees) and rolling lookback from 20/30/60/90/120/180/250 days (selected: 180). Settings are in `src/baselines.py`.

## Acknowledgments

Ethan Jia, Vivian Han, and Haoqing Li. Data: [Binance public spot archive](https://data.binance.vision/). Software: [PyTorch](https://pytorch.org/), [XGBoost](https://xgboost.readthedocs.io/), NumPy, pandas, scikit-learn, Matplotlib.
