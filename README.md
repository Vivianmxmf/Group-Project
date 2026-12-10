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
