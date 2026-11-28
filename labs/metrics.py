"""Features / metrics computed from OHLCV bars.

All functions take the output of ``resample()`` (or the raw 1-minute frame) and return a
``pd.Series`` (or ``DataFrame``) aligned to its index. Rolling statistics use only the
current and past bars, so the first ``n - 1`` values are NaN.

The market trades 24/7, so calendar-day windows are used: 30 (month), 90 (quarter), 365 (year).
"""

import numpy as np
import pandas as pd

from data_loader import resample

# --- Returns ------------------------------------------------------------------


def get_price_diff(data):
    """C_t - C_{t-1}."""
    return data["close"].diff()


def get_returns(data):
    """Simple return C_t / C_{t-1} - 1."""
    return data["close"].pct_change()


def get_logreturns(data):
    """ln(C_t / C_{t-1})."""
    return np.log(data["close"] / data["close"].shift(1))


# --- Oscillator ---------------------------------------------------------------


def get_oscilator(data, n):
    """Stochastic oscillator %K over the last `n` bars (0 = window low, 100 = window high).

    n=None uses all history up to t (all-time high / low).
    """
    if n is None:
        low, high = data["low"].cummin(), data["high"].cummax()
    else:
        low = data["low"].rolling(n, min_periods=n).min()
        high = data["high"].rolling(n, min_periods=n).max()
    return 100 * (data["close"] - low) / (high - low).replace(0, np.nan)  # flat window -> NaN


# --- Volatility ---------------------------------------------------------------


def get_volatility(data, n, periods_per_year=None):
    """Rolling std of log returns; annualized by sqrt(periods_per_year) if given."""
    vol = get_logreturns(data).rolling(n, min_periods=n).std()
    if periods_per_year is not None:
        vol = vol * np.sqrt(periods_per_year)
    return vol


def get_intraday_profile(data, rule="5min"):
    """Mean |log return| per time of day. Pass 1-minute data."""
    r = get_logreturns(resample(data, rule)).abs()
    return r.groupby(r.index.time).mean()


# --- Volume -------------------------------------------------------------------


def get_log_volume(data):
    """ln(1 + V)."""
    return np.log1p(data["volume"])


def get_log_volume_diff(data):
    """ln((1 + V_t) / (1 + V_{t-1}))."""
    return get_log_volume(data).diff()


def get_abnormal_volume(data, n_days):
    """ln(1+V) minus its mean at the same time of day over the previous `n_days` days.

    Pass intraday bars, e.g. resample(df, "1h").
    """
    z = get_log_volume(data)
    norm = z.groupby(z.index.time).transform(lambda s: s.shift(1).rolling(n_days, min_periods=n_days).mean())
    return z - norm


# --- Smoothing and standardization -------------------------------------------


def get_moving_average(series, n):
    """Simple moving average of any feature."""
    return series.rolling(n, min_periods=n).mean()


def get_ema(series, n):
    """Exponential moving average, span n."""
    return series.ewm(span=n, min_periods=n).mean()


def standardize(series, n, demean=True):
    """Rolling z-score (x - mean) / std, or x / std with demean=False."""
    std = series.rolling(n, min_periods=n).std()
    if not demean:
        return series / std
    return (series - series.rolling(n, min_periods=n).mean()) / std


# --- Relative returns ---------------------------------------------------------


def get_beta(asset_ret, market_ret, n):
    """Rolling beta, shifted one bar so beta at t uses only bars before t."""
    beta = asset_ret.rolling(n, min_periods=n).cov(market_ret) / market_ret.rolling(n, min_periods=n).var()
    return beta.shift(1)


def get_relative_returns(asset_ret, market_ret, n):
    """r_asset - beta * r_market."""
    return asset_ret - get_beta(asset_ret, market_ret, n) * market_ret


# --- Time features ------------------------------------------------------------


def get_time_features(data):
    """Time of day and day of week scaled to 0-1, plus sin/cos pairs (cyclic)."""
    idx = data.index
    time_of_day = (idx.hour * 60 + idx.minute) / 1440
    day_of_week = (idx.day_of_week + time_of_day) / 7
    return pd.DataFrame({
        "time_of_day": time_of_day, "day_of_week": day_of_week,
        "tod_sin": np.sin(2 * np.pi * time_of_day), "tod_cos": np.cos(2 * np.pi * time_of_day),
        "dow_sin": np.sin(2 * np.pi * day_of_week), "dow_cos": np.cos(2 * np.pi * day_of_week),
    }, index=idx)


# --- Fractional differentiation ----------------------------------------------


def get_ffd_weights(d, threshold=1e-3):
    """Fixed-width fractional differencing weights, cut once |w_k| < threshold."""
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < threshold:
            return np.array(w)
        w.append(w_k)
        k += 1


def frac_diff(series, d, threshold=1e-3):
    """Fractionally differenced series, e.g. frac_diff(np.log(daily["close"]), 0.4)."""
    w = get_ffd_weights(d, threshold)
    x = series.dropna()
    out = np.convolve(x.values, w, mode="valid")  # out[t] = sum_k w[k] * x[t-k]
    return pd.Series(out, index=x.index[len(w) - 1:]).reindex(series.index)


# --- Strategy evaluation ------------------------------------------------------


def get_pnl(position, returns):
    """PnL per bar: position decided at the end of t-1 earns the return of t."""
    return (position.shift(1) * returns).dropna()


def get_sharpe(pnl, periods_per_year):
    """Annualized Sharpe ratio."""
    return pnl.mean() / pnl.std() * np.sqrt(periods_per_year)


def get_min_pnl(pnl):
    """Lowest point of the cumulative PnL curve."""
    return pnl.cumsum().min()


# --- All together -------------------------------------------------------------


def get_features(data, n=90):
    """One feature table per asset, including a return x volume interaction."""
    logret = get_logreturns(data)
    feats = pd.DataFrame({
        "logreturn": logret,
        "logreturn_std": standardize(logret, n, demean=False),
        "oscilator_30": get_oscilator(data, 30),
        "oscilator_365": get_oscilator(data, 365),
        "volatility": get_volatility(data, n),
        "log_volume": get_log_volume(data),
        "log_volume_diff": get_log_volume_diff(data),
        "log_volume_z": standardize(get_log_volume(data), n),
        "frac_diff_04": frac_diff(np.log(data["close"]), 0.4),
    })
    feats["logreturn_x_volume"] = feats["logreturn_std"] * feats["log_volume_z"]  # interaction
    return feats
