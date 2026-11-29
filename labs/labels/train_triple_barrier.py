"""Triple-barrier labels, XGBoost vs transformer: training. Scoring is in evaluate_triple_barrier.py.

    uv run python train_triple_barrier.py long             # a run from config.json (remote, GPU)
    uv run python train_triple_barrier.py quick            # small CPU check, same as the notebook

All settings come from config.json: "defaults" plus the overrides of the named run. Paths in it ("out",
"data_dir") are relative to the config file.

Every expensive stage is cached in "out", so re-running after a kill skips finished work:
labeling_params.json + fit_diagnostics.csv, labels.pkl, xgb.json, transformer_<config>/last.pt (resumed) and best.pt.
Runs with the same data settings can share one "out": labels and the XGBoost model are reused.

For evaluation it writes: dataset.json (rule, horizon), rows.pkl (period, label, trade_return of every row) and
predictions/<model>.pkl (class probabilities on the val and test rows; one file for xgb, one per transformer config).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # labs/: data_loader, metrics

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from data_loader import load_all  # noqa: E402
from features import PERIODS, build_dataset  # noqa: E402
from labeling import TripleBarrier, to_class_index  # noqa: E402
from models import BarTransformer, WindowDataset, scale_features  # noqa: E402
from run_config import DEFAULT_CONFIG, load_run  # noqa: E402
from training import fit_transformer, fit_xgb, get_device, predict_transformer  # noqa: E402

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', help='run name in the config')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    return p.parse_args()


def main():
    cli = parse_args()
    args = load_run(cli.config, cli.run)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / 'log.txt', 'a')

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    periods = PERIODS | {'train': (args.train_start, PERIODS['train'][1])}
    start, stop, step = args.x_grid
    x_grid = np.round(np.arange(start, stop + step / 2, step), 4)
    device = get_device()
    window_bars = int(pd.Timedelta(args.window) / pd.Timedelta(args.rule))
    log(f'run {args.run}: {vars(args)} | device {device} | window {window_bars} bars')

    # --- data, features, labels ---------------------------------------------------------------------------
    t0 = time.time()
    minute_all = load_all(args.assets, years=args.years, data_dir=args.data_dir)
    ds = build_dataset(minute_all, args.rule, args.horizon, window_bars=window_bars, periods=periods)
    log(f"dataset: {len(ds.feature_names)} features, {ds.rows['period'].value_counts().to_dict()} ({time.time() - t0:.0f}s)")

    lab = TripleBarrier(args.horizon, x_grid=x_grid)
    params_path, labels_path = out / 'labeling_params.json', out / 'labels.pkl'
    if params_path.exists():
        params = json.loads(params_path.read_text())
    else:
        t0 = time.time()
        params, diagnostics = lab.fit(ds, ds.rows[ds.rows['period'] == 'train'])
        diagnostics.to_csv(out / 'fit_diagnostics.csv')
        params_path.write_text(json.dumps(params))
        log(f'fit labeling: {params} ({time.time() - t0:.0f}s)')
    if labels_path.exists():
        labels = pd.read_pickle(labels_path)
    else:
        t0 = time.time()
        labels = lab.label(ds, ds.rows, params)
        labels.to_pickle(labels_path)
        log(f'labels ({time.time() - t0:.0f}s)')
    rows = ds.rows.join(labels)
    rows[['period', 'label', 'trade_return']].to_pickle(out / 'rows.pkl')
    (out / 'dataset.json').write_text(json.dumps({'rule': args.rule, 'horizon': args.horizon}))
    log('class shares:\n' + rows.groupby('period')['label'].value_counts(normalize=True).unstack().round(3).to_string())

    y = to_class_index(rows['label'], lab.classes)
    parts = {p: (rows['period'] == p).to_numpy() for p in ('train', 'val', 'test')}
    t = rows.index.get_level_values('timestamp')
    val_grid = parts['val'] & (t == t.floor('15min'))  # early stopping on a 15-minute grid, to keep it fast
    X_tab = ds.features_at(rows)
    eval_mask = parts['val'] | parts['test']  # predictions are saved for these rows
    eval_rows = rows.index[eval_mask]
    def save_predictions(name, proba):
        (out / 'predictions').mkdir(parents=True, exist_ok=True)  # created here: the run can last hours
        pd.DataFrame(proba, index=eval_rows, columns=lab.classes).to_pickle(out / 'predictions' / f'{name}.pkl')

    # --- XGBoost --------------------------------------------------------------------------------------------
    t0 = time.time()
    xgb = fit_xgb(X_tab[parts['train']], y[parts['train']], X_tab[val_grid], y[val_grid],
                  path=out / 'xgb.json', n_estimators=args.xgb_trees)
    save_predictions('xgb', xgb.predict_proba(X_tab[eval_mask]))
    log(f'xgb: best iteration {xgb.best_iteration} ({time.time() - t0:.0f}s)')

    # --- Transformer ----------------------------------------------------------------------------------------
    X_all = torch.from_numpy(scale_features(ds.stacked_features(), X_tab[parts['train']])).to(device)
    del X_tab
    end = ds.global_pos(rows)
    windows = {p: WindowDataset(X_all, end[parts[p]], y[parts[p]], window_bars) for p in ('train', 'val')}
    train_ds, val_ds = windows['train'], windows['val']
    if args.max_train_rows and args.max_train_rows < len(train_ds):
        sample = np.sort(np.random.default_rng(0).choice(len(train_ds), args.max_train_rows, replace=False))
        train_ds = WindowDataset(X_all, train_ds.end[sample].cpu(), train_ds.y[sample].cpu(), window_bars)
    if args.val_every > 1:  # early-stopping validation on every n-th row (faster)
        n = args.val_every
        val_ds = WindowDataset(X_all, val_ds.end[::n].cpu(), val_ds.y[::n].cpu(), window_bars)

    # each architecture gets its own checkpoint folder, so configs can be compared in one --out (labels/xgb shared)
    tag = (f'w{window_bars}_d{args.d_model}_l{args.layers}_h{args.heads}_ff{args.d_ff or 2 * args.d_model}'
           f'_do{args.dropout}_lr{args.lr}_wd{args.weight_decay}_bs{args.batch_size}')
    torch.manual_seed(0)
    model = BarTransformer(X_all.shape[1], len(lab.classes), window_bars, d_model=args.d_model, n_heads=args.heads,
                           n_layers=args.layers, d_ff=args.d_ff, dropout=args.dropout)
    log(f'transformer {tag}: {sum(p.numel() for p in model.parameters()):,} parameters, {len(train_ds):,} train windows')
    model = fit_transformer(model, train_ds, val_ds, out / f'transformer_{tag}', epochs=args.epochs,
                            batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                            patience=args.patience, log=log)
    eval_ds = WindowDataset(X_all, end[eval_mask], y[eval_mask], window_bars)
    save_predictions(f'transformer_{tag}', predict_transformer(model, eval_ds))
    log(f'predictions saved in {out / "predictions"}')


if __name__ == '__main__':
    main()
