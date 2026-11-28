"""Features per bar, train/val/test periods, and the dataset shared by all models and labelings.

A Dataset keeps the full feature matrix for every bar of every asset, plus `rows`: the sample rows
(asset, timestamp) -> pos, period. Labelings add columns to the rows, models read features at rows.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # labs/: data_loader, metrics

from data_loader import resample  # noqa: E402
from metrics import (  # noqa: E402
    get_abnormal_volume, get_log_volume, get_log_volume_diff, get_logreturns, get_oscilator,
    get_relative_returns, get_time_features, get_volatility, standardize,
)

PERIODS = {'train': ('1906', '1911'), 'val': ('1911', '1912'), 'test': ('1912', '1913')}


def bars_per_hour(rule):
    return int(pd.Timedelta('1h') / pd.Timedelta(rule))


def build_features(data, market_ret, bph):
    """Features at bar t use only bars <= t. Windows are in hours, converted with bars per hour `bph`."""
    h, day, week, month = bph, 24 * bph, 168 * bph, 720 * bph
    logret = get_logreturns(data)
    vol_day, vol_month = get_volatility(data, day), get_volatility(data, month)
    log_volume = get_log_volume(data)
    feats = pd.DataFrame({
        'ret_1': logret / vol_month,
        'ret_2': logret.shift(1) / vol_month,
        'ret_3': logret.shift(2) / vol_month,
        'ret_hour': logret.rolling(h).sum() / (vol_month * np.sqrt(h)),
        'ret_4h': logret.rolling(4 * h).sum() / (vol_month * np.sqrt(4 * h)),
        'ret_day': logret.rolling(day).sum() / (vol_month * np.sqrt(day)),
        'ret_week': logret.rolling(week).sum() / (vol_month * np.sqrt(week)),
        'osc_hour': get_oscilator(data, h) / 100,
        'osc_day': get_oscilator(data, day) / 100,
        'osc_week': get_oscilator(data, week) / 100,
        'osc_month': get_oscilator(data, month) / 100,
        'vol_regime': np.log(vol_day / vol_month),
        'volume_z': standardize(log_volume, month),
        'volume_diff': get_log_volume_diff(data),
        'volume_abnormal': get_abnormal_volume(data, 30),
        'market_ret': market_ret / market_ret.rolling(month).std(),
        'relative_ret': get_relative_returns(logret, market_ret, month) / vol_month,
    }, index=data.index)
    feats = feats.join(get_time_features(data)[['tod_sin', 'tod_cos', 'dow_sin', 'dow_cos']])
    return feats.replace([np.inf, -np.inf], np.nan).astype(np.float32)


def period_of(index, horizon, periods=PERIODS):
    """Period name per timestamp; '' for the last `horizon` of each period (purged: the label reaches past its end)."""
    out = np.full(len(index), '', dtype=object)
    for name, (start, end) in periods.items():
        out[(index >= pd.Timestamp(start)) & (index + horizon < pd.Timestamp(end))] = name
    return out


@dataclass
class Dataset:
    rule: str
    bars: dict            # asset -> OHLCV bars at `rule`
    minute: dict          # asset -> 1-minute bars (for resolving barrier ties)
    features: dict        # asset -> float32 [n_bars, F], every bar
    feature_names: list
    rows: pd.DataFrame    # index (asset, timestamp); columns pos, period

    @property
    def bar_len(self):
        return pd.Timedelta(self.rule)

    def offsets(self):
        """Start of each asset in the stacked feature matrix."""
        sizes = [len(self.features[a]) for a in self.features]
        return dict(zip(self.features, np.cumsum([0] + sizes[:-1])))

    def stacked_features(self):
        return np.concatenate(list(self.features.values()))

    def global_pos(self, rows):
        """Position of each row in stacked_features()."""
        off = self.offsets()
        assets = rows.index.get_level_values('asset')
        return rows['pos'].to_numpy() + np.array([off[a] for a in assets])

    def features_at(self, rows):
        """Feature matrix [len(rows), F] of the given rows (for tabular models)."""
        return self.stacked_features()[self.global_pos(rows)]


def build_dataset(minute_all, rule, horizon, window_bars=1, train_grid='15min', periods=PERIODS):
    """Features for every bar and the sample rows: train rows on `train_grid`, val/test every bar.

    A row is kept only if its last `window_bars` feature rows have no NaN (so every model sees the same rows)
    and its label window (`horizon`) fits inside the data.
    """
    horizon = pd.Timedelta(horizon)
    horizon_bars = int(horizon / pd.Timedelta(rule))
    bars = minute_all if rule == '1min' else {a: resample(m, rule) for a, m in minute_all.items()}
    market = pd.DataFrame({a: get_logreturns(b) for a, b in bars.items()}).mean(axis=1)
    assets = list(bars)

    features, rows = {}, {}
    for a, b in bars.items():
        f = build_features(b, market.reindex(b.index), bars_per_hour(rule))
        for other in assets:  # one-hot: which asset
            f[f'asset_{other}'] = np.float32(other == a)
        bad = f.isna().any(axis=1).to_numpy()
        window_ok = pd.Series(bad).rolling(window_bars, min_periods=window_bars).sum().eq(0).to_numpy()
        period = period_of(b.index, horizon, periods)
        on_grid = b.index == b.index.floor(train_grid)
        keep = (((period == 'train') & on_grid) | np.isin(period, ['val', 'test'])) & window_ok
        keep &= np.arange(len(b)) + horizon_bars < len(b)
        features[a] = f.to_numpy()
        rows[a] = pd.DataFrame({'pos': np.flatnonzero(keep), 'period': period[keep]}, index=b.index[keep])
    rows = pd.concat(rows, names=['asset', 'timestamp'])
    return Dataset(rule, bars, minute_all, features, list(f.columns), rows)
