"""Label-agnostic evaluation: accuracy and log loss on the label, plus scorer functions passed in.

A scorer is `scorer(rows, proba, classes) -> dict`. `rows` are the evaluated rows (index (asset, timestamp),
column 'label' and any extra columns from the labeling); proba[:, k] = P(class classes[k]).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # labs/: metrics

from metrics import get_min_pnl, get_sharpe  # noqa: E402


def evaluate(name, rows, proba, classes, scorers=()):
    y = rows['label'].to_numpy()
    pred = classes[proba.argmax(axis=1)]
    out = {
        'accuracy': (pred == y).mean(),
        'log_loss': log_loss(y, np.clip(proba, 1e-7, 1), labels=classes),
    }
    out.update({f'pred_share_{c}': (pred == c).mean() for c in classes})
    for scorer in scorers:
        out.update(scorer(rows, proba, classes))
    return pd.Series(out, name=name)


def constant_proba(n, p):
    return np.tile(np.asarray(p, dtype=np.float64), (n, 1))


def baselines(rows, train_labels, classes):
    """name -> proba: class prior from the training rows, always up, always down (for a [-1, 0, 1] labeling)."""
    prior = pd.Series(train_labels).value_counts(normalize=True).reindex(classes, fill_value=0).to_numpy()
    out = {'class prior': constant_proba(len(rows), prior)}
    if list(classes) == [-1, 0, 1]:
        out['always up'] = constant_proba(len(rows), [0.1, 0.1, 0.8])
        out['always down'] = constant_proba(len(rows), [0.8, 0.1, 0.1])
    return out


# --- Triple barrier: trade the barrier ----------------------------------------------------------------


def barrier_positions(proba, classes, threshold):
    """+1 if P(up) - P(down) > threshold, -1 if P(down) - P(up) > threshold, else 0."""
    edge = proba[:, list(classes).index(1)] - proba[:, list(classes).index(-1)]
    return np.where(edge > threshold, 1, np.where(edge < -threshold, -1, 0))


def barrier_trade_returns(rows, proba, classes, threshold, cost=0.0):
    """Position (+1/-1/0) and net log return of each row's trade; `cost` (bps per round trip) is paid by every
    trade taken."""
    position = barrier_positions(proba, classes, threshold)
    net = position * rows['trade_return'].to_numpy() - (position != 0) * cost / 1e4
    return position, net


def barrier_pnl(rows, proba, classes, threshold, horizon_bars, cost=0.0):
    """PnL per timestamp. A trade opens at every bar (it overlaps the next horizon_bars), so each is sized
    1 / horizon_bars; booked at entry, averaged over assets."""
    position, net = barrier_trade_returns(rows, proba, classes, threshold, cost)
    trade = pd.Series(net / horizon_bars, index=rows.index)
    return trade.groupby(level='timestamp').mean(), position


def barrier_pnl_scorer(threshold, horizon_bars, cost=0.0):
    """Sharpe is computed on daily PnL (annualized with 365): per-bar PnL of overlapping trades is strongly
    autocorrelated, and scaling it by sqrt(bars per year) would overstate Sharpe by ~sqrt(horizon_bars).
    mean_trade_bps: average net return of a trade taken, in basis points (after `cost`)."""
    def scorer(rows, proba, classes):
        pnl, position = barrier_pnl(rows, proba, classes, threshold, horizon_bars, cost)
        _, net = barrier_trade_returns(rows, proba, classes, threshold, cost)
        daily = pnl.resample('1D').sum()
        traded = position != 0
        return {
            'total_logret': pnl.sum(),
            'sharpe': get_sharpe(daily, 365) if daily.std() > 0 else np.nan,
            'min_pnl': get_min_pnl(pnl),
            'in_market': traded.mean(),
            'hit_rate': (net[traded] > 0).mean() if traded.any() else np.nan,
            'mean_trade_bps': net[traded].mean() * 1e4 if traded.any() else np.nan,
        }
    return scorer
