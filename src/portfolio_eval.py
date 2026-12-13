"""Score prediction files: MAE, and the realized risk of portfolios built from them.

Run from the repository root:

    python -m src.portfolio_eval                         # every pred_*_test.csv in results/predictions
    python -m src.portfolio_eval --split val
    python -m src.portfolio_eval --files results/predictions/pred_xgb_test.csv my_model.csv
    python -m src.portfolio_eval --assets 5 --holding 20

A prediction file needs the columns date, coin_a, coin_b, pred, where date is the
last input day (the format of results/predictions). Any model can be scored.

1. MAE against the targets of src.baselines.build_samples (the rules of src/train.py),
   so the MAE of a baseline file equals results/baselines/mae_summary.csv.
2. Portfolios. Every `holding` days from the first day of the split, among the coins
   with a prediction that day, choose `assets` coins with the lowest average predicted
   pairwise correlation (greedy), hold them with equal weights for the next `holding`
   days, and measure with the realized simple returns:
     realized volatility    = std of daily portfolio returns x sqrt(365)
     diversification ratio  = weighted mean of the coins' volatilities / portfolio volatility
     realized correlation   = mean realized pairwise correlation of the chosen coins
   Two references use the same days: "oracle" chooses with the true future correlation,
   "all coins" holds every coin with a prediction, with equal weights.

Outputs
    results/portfolio/summary_{split}.csv   one row per prediction file and reference
    results/portfolio/periods_{split}.csv   one row per file and holding period
    results/portfolio/portfolio_{split}.png realized volatility and diversification over time
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import PREDICTIONS_DIR, RESULTS_DIR, build_samples, read_simple_returns
from .config import HORIZON_DAYS, TRAINING_DATA

PORTFOLIO_DIR = RESULTS_DIR / 'portfolio'
ANNUAL_FACTOR = np.sqrt(365) # volatility annualization factor
KEYS = ['date', 'coin_a', 'coin_b']

def read_predictions(path: Path) -> pd.DataFrame:
    # pred is predicted correlation
    pred = pd.read_csv(path, parse_dates=['date'])

    # check missing column
    missing = {'date', 'coin_a', 'coin_b', 'pred'} - set(pred.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')

    # lexi check and swap
    swap = pred['coin_a'] > pred['coin_b']
    pred.loc[swap, ['coin_a', 'coin_b']] = pred.loc[swap, ['coin_b', 'coin_a']].to_numpy()

    # delete duplicate rows
    return pred.drop_duplicates(KEYS)[KEYS + ['pred']]


def attach_targets(pred: pd.DataFrame, samples:pd.DataFrame, split:str) -> pd.DataFrame:
    ''' match pred corr and ground-truth corr '''
    # dataframe from training/val/testing sets
    targets = samples[samples['split'] == split][KEYS + ['target']].copy()

    # lexi check and swap
    swap = targets['coin_a'] > targets['coin_b']
    targets.loc[swap, ['coin_a', 'coin_b']] = targets.loc[swap, ['coin_b', 'coin_a']].to_numpy()

    # first date, last date in the dataset
    first, last = targets['date'].min(), targets['date'].max()

    # all days within the range
    pred = pred[(pred['date'] >= first) & (pred['date'] <= last)]

    # merge predicted corr and ground-truth corr
    return pred.merge(targets, on=KEYS, how='left')


def choose_assets(day: pd.DataFrame, column: str, count: int | None) -> list[str]:
    ''' select low-corr assets '''
    # same day data
    coins = sorted(set(day['coin_a']) | set(day['coin_b']))
    if count is None or count >= len(coins):
        return coins

    # map {coin : index}, create symmetric matrix
    index = {c: i for i, c in enumerate(coins)}
    matrix = np.ones((len(coins), len(coins)))
    values = day[column].fillna(1.0).to_numpy() # column='pred'
    a = day['coin_a'].map(index).to_numpy()
    b = day['coin_b'].map(index).to_numpy()
    matrix[a, b] = values
    matrix[b, a] = values
    np.fill_diagonal(matrix, np.inf)

    # find two assets with the lowest correlation coefficient.
    row, col = np.unravel_index(np.argmin(matrix), matrix.shape)
    chosen = [row, col]

    # find count assets with the lowest correlation coefficient.
    while len(chosen) < count:
        rest = [c for c in range(len(coins)) if c not in chosen]
        chosen.append(rest[int(np.argmin([matrix[c, chosen].mean() for c in rest]))])
    return [coins[c] for c in chosen]


def realized_risk(returns: pd.DataFrame, coins: list[str], day: int, holding: int) -> dict:
    ''' show realized volatility, diversification ratio and realized corr '''
    # holding period
    window = returns.iloc[day + 1: day + 1 + holding][coins]

    # handle missing values
    missing_observations = int(window.isna().sum().sum())
    window = window.fillna(0.0)

    weights = np.full(len(coins), 1 / len(coins))
    portfolio = window.to_numpy() @ weights

    # real daily volatility of the portfolio
    portfolio_vol = portfolio.std(ddof=1)
    # the volatility of each asset
    coin_vol = window.std(ddof=1).to_numpy()
    # actual correlation coefficient
    corr = window.corr().to_numpy()[np.triu_indices(len(coins), 1)]

    return {
        'realized_vol': portfolio_vol * ANNUAL_FACTOR,
        'diversification_ratio': float(weights @ coin_vol / portfolio_vol),
        'realized_corr': float(np.nanmean(corr)),
        'missing_days': missing_observations,
    }


def portfolio_periods(pred: pd.DataFrame, returns: pd.DataFrame, column: str, count: int | None, holding: int) -> pd.DataFrame:

    # divide date
    dates = returns.index
    first = dates.get_loc(pred['date'].min())
    last = dates.get_loc(pred['date'].max()) + HORIZON_DAYS
    by_date = dict(tuple(pred.groupby('date')))
    rows = []

    # select portfolios and get realized risk
    for day in range(first, last - holding + 1, holding):
        if dates[day] not in by_date:
            continue
        coins = choose_assets(by_date[dates[day]], column, count)
        rows.append({
            'date': dates[day].date(),
            'eligible': len(set(by_date[dates[day]]['coin_a']) | set(by_date[dates[day]]['coin_b'])),
            'chosen': ' '.join(c.removesuffix('USDT') for c in coins),
            ** realized_risk(returns, coins, day, holding),
        })

    return pd.DataFrame(rows)

def summarize(name: str, mae: float, rows: int, periods: pd.DataFrame) -> dict:
    return {
        'method': name,
        'mae': mae,
        'rows': rows,
        'periods': len(periods),
        'realized_vol': periods['realized_vol'].mean(),
        'diversification_ratio': periods['diversification_ratio'].mean(),
        'realized_corr': periods['realized_corr'].mean(),
    }

def plot(periods: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    colors = plt.get_cmap('tab20').colors
    references = {'oracle': ("black", "-"), "all coins": ("grey", "--")}
    models = [m for m in periods['method'].unique() if m not in references]
    for name, group in periods.groupby('method', sort=False):
        dates = pd.to_datetime(group['date'])
        color, style = references.get(name, (colors[models.index(name) % 20] if name in models else None, '-'))
        width = 2.2 if name in references else 1.2
        for ax, column in zip(axes, ['realized_vol', 'diversification_ratio']):
            ax.plot(dates, group[column], style, color=color, linewidth=width, marker='o', markersize=2.5, label=name)
    axes[0].set_ylabel('Realized Volatility')
    axes[1].set_ylabel('Diversification Ratio')
    axes[1].set_xlabel('Decision Date')
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--files', type=Path, nargs='+', help='default: results/predictions/pred_*_{split}.csv')
    parser.add_argument('--assets', type=int, default=5, help='coins in each portfolio')
    parser.add_argument('--holding', type=int, default=HORIZON_DAYS, help='days between decisions')
    parser.add_argument('--data', type=Path, default=TRAINING_DATA)
    args = parser.parse_args()
    files = args.files or sorted(PREDICTIONS_DIR.glob(f'pred_*_{args.split}.csv'))
    if not files:
        parser.error("No predictions file")

    returns = read_simple_returns(args.data)
    samples = build_samples(returns)
    summary, all_periods = [], []

    for path in files:
        name = path.stem.removeprefix("pred_").removesuffix(f"_{args.split}")
        try:
            pred = attach_targets(read_predictions(path), samples, args.split)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        scored = pred.dropna(subset=["target"])
        if len(scored) < len(pred):
            print(f"{name}: {len(pred) - len(scored)} rows have no target and are left out of the MAE.")

        # mae
        mae = float(np.abs(scored["pred"] - scored["target"]).mean())
        # realized risk
        periods = portfolio_periods(pred, returns, "pred", args.assets, args.holding)
        summary.append(summarize(name, mae, len(scored), periods))
        all_periods.append(periods.assign(method=name))
        print(f"{name:12s} MAE {mae:.4f}  vol {summary[-1]['realized_vol']:.2%}  "
              f"DR {summary[-1]['diversification_ratio']:.3f}")

    # References on the rows of the first file: they do not use its predictions.
    reference = attach_targets(read_predictions(files[0]), samples, args.split)
    for name, column, count in [("oracle", "target", args.assets), ("all coins", "pred", None)]:
        periods = portfolio_periods(reference, returns, column, count, args.holding)
        summary.append(summarize(name, np.nan, len(reference), periods))
        all_periods.append(periods.assign(method=name))

    PORTFOLIO_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(summary)
    periods = pd.concat(all_periods, ignore_index=True)
    table.to_csv(PORTFOLIO_DIR / f"summary_{args.split}.csv", index=False)
    periods.to_csv(PORTFOLIO_DIR / f"periods_{args.split}.csv", index=False)
    plot(periods, PORTFOLIO_DIR / f"portfolio_{args.split}.png")

    print()
    print(table.to_string(index=False, formatters={
        "mae": "{:.4f}".format, "realized_vol": "{:.2%}".format,
        "diversification_ratio": "{:.3f}".format, "realized_corr": "{:.3f}".format,
    }))
    print(f"\nSaved to {PORTFOLIO_DIR}")

if __name__ == "__main__":
    main()