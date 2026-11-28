"""Labelings. Each one is an object with:

    name, classes (ordered array of label values), horizon (how far the label looks ahead)
    fit(ds, train_rows)       -> params (dict, learned on training rows only), diagnostics (DataFrame or None)
    label(ds, rows, params)   -> DataFrame aligned to rows: 'label' + extra columns its scorers need
    scorers(rule, params, ...) -> list of scorer functions for evaluation.evaluate() (rule = bar size)

Training code only sees class indices 0 … K-1, so a new labeling is a new class here and nothing else.
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from evaluation import barrier_pnl_scorer


def class_shares(labels, classes):
    return pd.Series(labels).value_counts(normalize=True).reindex(classes, fill_value=0.0)


# --- Triple barrier -------------------------------------------------------------------------------------


def first_touch(bars, pos, x, horizon_bars, chunk=50_000):
    """For bars at positions `pos`: offset (1 … horizon_bars) of the first bar whose high reaches close * (1 + x)
    and of the first bar whose low reaches close * (1 - x). horizon_bars + 1 = not touched."""
    close, high, low = (bars[c].to_numpy() for c in ('close', 'high', 'low'))
    high_win = sliding_window_view(high, horizon_bars)  # row i = bars i … i + horizon_bars - 1
    low_win = sliding_window_view(low, horizon_bars)
    assert pos.max() + horizon_bars < len(close), 'barrier window runs past the end of the data'
    never = horizon_bars + 1
    up, dn = np.empty(len(pos), dtype=np.int32), np.empty(len(pos), dtype=np.int32)
    for s in range(0, len(pos), chunk):
        p = pos[s:s + chunk]
        hit_up = high_win[p + 1] >= (close[p] * (1 + x))[:, None]  # bars t+1 … t+horizon_bars
        hit_dn = low_win[p + 1] <= (close[p] * (1 - x))[:, None]
        up[s:s + chunk] = np.where(hit_up.any(axis=1), hit_up.argmax(axis=1) + 1, never)
        dn[s:s + chunk] = np.where(hit_dn.any(axis=1), hit_dn.argmax(axis=1) + 1, never)
    return up, dn


def resolve_ties(bars, minute, pos, x, up, dn, horizon_bars, bar_len):
    """Both barriers touched inside the same coarse bar: replay that bar's 1-minute data to see which came first.
    Returns (indices of tied rows, their labels); 0 if both are touched in the same minute too."""
    ties = np.flatnonzero((up == dn) & (up <= horizon_bars))
    if len(ties) == 0:
        return ties, np.zeros(0, dtype=np.int8)
    k = int(bar_len / pd.Timedelta('1min'))  # minutes per bar
    close = bars['close'].to_numpy()[pos[ties]]
    start = bars.index[pos[ties] + up[ties]]
    a = minute.index.searchsorted(start)
    n = minute.index.searchsorted(start + bar_len) - a  # minutes present in that bar (some may be missing)
    pad = np.full(k, np.nan)
    high = sliding_window_view(np.concatenate([minute['high'].to_numpy(), pad]), k)[a]
    low = sliding_window_view(np.concatenate([minute['low'].to_numpy(), pad]), k)[a]
    in_bar = np.arange(k) < n[:, None]
    hit_up = (high >= (close * (1 + x))[:, None]) & in_bar
    hit_dn = (low <= (close * (1 - x))[:, None]) & in_bar
    first_up = np.where(hit_up.any(axis=1), hit_up.argmax(axis=1), k)
    first_dn = np.where(hit_dn.any(axis=1), hit_dn.argmax(axis=1), k)
    return ties, np.sign(first_dn - first_up).astype(np.int8)


def triple_barrier(bars, pos, x, horizon_bars, minute=None, bar_len=None):
    """Labels (+1 upper first, -1 lower first, 0 neither within horizon_bars) and the log return of the
    barrier trade entered long at close[pos]: ln(1+x), ln(1-x), or the return at the time limit."""
    up, dn = first_touch(bars, pos, x, horizon_bars)
    labels = np.where(up < dn, 1, np.where(dn < up, -1, 0)).astype(np.int8)
    if minute is not None:
        ties, tie_labels = resolve_ties(bars, minute, pos, x, up, dn, horizon_bars, bar_len)
        labels[ties] = tie_labels
    close = bars['close'].to_numpy()
    timeout = np.log(close[pos + horizon_bars] / close[pos])
    trade_return = np.select([labels == 1, labels == -1], [np.log1p(x), np.log1p(-x)], timeout)
    return labels, trade_return


class TripleBarrier:
    name = 'triple_barrier'
    classes = np.array([-1, 0, 1])  # down, none, up

    def __init__(self, horizon='4h', x_grid=np.round(np.arange(0.001, 0.0251, 0.0005), 4)):
        self.horizon = pd.Timedelta(horizon)
        self.x_grid = x_grid

    def horizon_bars(self, rule):
        return int(self.horizon / pd.Timedelta(rule))

    def label(self, ds, rows, params):
        parts = []
        for a, part in rows.groupby(level='asset', sort=False):
            minute = ds.minute[a] if ds.rule != '1min' else None
            labels, ret = triple_barrier(ds.bars[a], part['pos'].to_numpy(), params['x'], self.horizon_bars(ds.rule),
                                         minute, ds.bar_len)
            parts.append(pd.DataFrame({'label': labels, 'trade_return': ret}, index=part.index))
        return pd.concat(parts).reindex(rows.index)

    def fit(self, ds, train_rows):
        """Pick the barrier x whose worst class share is closest to 1/3 on the training rows."""
        table = pd.DataFrame(
            [class_shares(self.label(ds, train_rows, {'x': x})['label'], self.classes) for x in self.x_grid],
            index=pd.Index(self.x_grid, name='x'),
        )
        table.columns = ['down', 'none', 'up']
        table['imbalance'] = (table - 1 / 3).abs().max(axis=1)
        return {'x': float(table['imbalance'].idxmin())}, table

    def scorers(self, rule, params, threshold=0.0, cost=0.0):
        return [barrier_pnl_scorer(threshold, self.horizon_bars(rule), cost)]


def to_class_index(labels, classes):
    """Label values -> 0 … K-1 (the order of `classes`), for training."""
    idx = pd.Index(classes).get_indexer(np.asarray(labels))
    assert (idx >= 0).all(), 'label value not in classes'
    return idx
