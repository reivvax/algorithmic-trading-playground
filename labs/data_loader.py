"""Loading and re-bucketing the workshop OHLCV data.

Five assets (``a`` … ``e``), 1-minute bars, one CSV per year in ``train/asset_<x>/``.
Columns: ``timestamp, open, high, low, close, volume``. Some minutes are missing.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "train"
ASSETS = "abcde"

OHLCV_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def load_asset(asset, years=None, data_dir=DATA_DIR):
    """Load 1-minute bars for one asset, e.g. load_asset("a", years=[1910, 1911])."""
    folder = Path(data_dir) / f"asset_{asset.lower()}"
    files = sorted(folder.glob("*.csv"))
    if years is not None:
        years = set(years)
        files = [f for f in files if int(f.stem.split("_")[2]) in years]
    if not files:
        raise FileNotFoundError(f"no files for asset {asset!r} in {folder} (years={years})")
    df = pd.concat((pd.read_csv(f, parse_dates=["timestamp"]) for f in files), ignore_index=True)
    return df.set_index("timestamp").sort_index()


def load_all(assets=ASSETS, years=None, data_dir=DATA_DIR):
    """{asset: 1-minute frame} for several assets."""
    return {a: load_asset(a, years, data_dir) for a in assets}


def resample(df, rule):
    """Aggregate 1-minute bars into bigger candles ("5min", "1h", "1D", "1W" …)."""
    out = df.resample(rule).agg(OHLCV_AGG)
    return out.dropna(subset=["open"])  # drop periods with no bars at all


def get_volume_bars(data, volume_per_bar):
    """Volume-time bars: a new bar every `volume_per_bar` units traded. Pass 1-minute data.

    Each bar is stamped with the time of its last minute (when it is complete).
    """
    # volume traded before each minute; the minute that crosses the threshold closes the bar
    bar_id = data["volume"].cumsum().shift(fill_value=0) // volume_per_bar
    bars = data.reset_index().groupby(bar_id.values).agg({"timestamp": "last", **OHLCV_AGG})
    return bars.set_index("timestamp")
