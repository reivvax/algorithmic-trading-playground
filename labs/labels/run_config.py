"""Run settings from config.json: "defaults" merged with the overrides of one named run."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # labs/: data_loader

from data_loader import DATA_DIR  # noqa: E402

DEFAULT_CONFIG = Path(__file__).with_name('config.json')


def load_run(config_path, run):
    """defaults | runs[run]; unknown keys are an error (catches typos). Paths resolved relative to the config."""
    config_path = Path(config_path).resolve()  # absolute paths: independent of the working directory
    config = json.loads(config_path.read_text())
    if run not in config['runs']:
        raise SystemExit(f"run {run!r} not in {config_path}; available: {', '.join(config['runs'])}")
    unknown = set(config['runs'][run]) - set(config['defaults'])
    if unknown:
        raise SystemExit(f'run {run!r} has unknown keys: {sorted(unknown)}')
    cfg = config['defaults'] | config['runs'][run]
    cfg['out'] = config_path.parent / cfg['out']
    cfg['data_dir'] = config_path.parent / cfg['data_dir'] if cfg['data_dir'] else DATA_DIR
    return SimpleNamespace(run=run, **cfg)
