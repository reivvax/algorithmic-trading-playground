"""Triple-barrier labels, XGBoost vs transformer: the whole pipeline in one go.

    uv run python run_triple_barrier.py --out runs/tb_5min            # full run (remote, GPU)
    uv run python run_triple_barrier.py --out runs/quick --quick      # small CPU check, same as the notebook

Every expensive stage is cached in --out, so re-running after a kill skips finished work:
labeling_params.json + fit_diagnostics.csv, labels.pkl, xgb.json, transformer_<config>/last.pt (resumed) and best.pt.
Outputs: results_<config>_t<threshold>_{val,test}.csv, pnl_<config>_t<threshold>.png, log.txt.
Different transformer configs can share one --out: labels and the XGBoost model are reused.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # labs/: data_loader, metrics

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from data_loader import ASSETS, DATA_DIR, load_all  # noqa: E402
from evaluation import baselines, barrier_pnl, evaluate  # noqa: E402
from features import PERIODS, build_dataset  # noqa: E402
from labeling import TripleBarrier, to_class_index  # noqa: E402
from models import BarTransformer, WindowDataset, scale_features  # noqa: E402
from training import fit_transformer, fit_xgb, get_device, predict_transformer  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--rule', default='5min')
    p.add_argument('--horizon', default='4h')
    p.add_argument('--window', default='5h', help='transformer history, converted to bars')
    p.add_argument('--threshold', type=float, default=0.0, help='min P(up) - P(down) to take a position')
    p.add_argument('--data-dir', type=Path, default=DATA_DIR)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--d-model', type=int, default=64)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--d-ff', type=int, default=None, help='feed-forward width (default 2 * d_model)')
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--xgb-trees', type=int, default=1000)
    p.add_argument('--max-train-rows', type=int, default=None, help='random sample of training rows (transformer)')
    p.add_argument('--quick', action='store_true', help='2 assets, 1909-1912, tiny models: a CPU smoke test')
    return p.parse_args()


def main():
    args = parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / 'log.txt', 'a')

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
        print(line, flush=True)
        log_file.write(line + '\n')
        log_file.flush()

    assets, years, periods = ASSETS, None, PERIODS
    x_grid = np.round(np.arange(0.001, 0.0251, 0.0005), 4)
    if args.quick:
        assets, years = 'ab', [1909, 1910, 1911, 1912]
        periods = {'train': ('1909', '1911'), 'val': PERIODS['val'], 'test': PERIODS['test']}
        x_grid = np.round(np.arange(0.002, 0.0161, 0.002), 4)
        args.epochs, args.xgb_trees = 2, 50
        args.max_train_rows = args.max_train_rows or 20_000
    device = get_device()
    window_bars = int(pd.Timedelta(args.window) / pd.Timedelta(args.rule))
    log(f'args {vars(args)} | device {device} | window {window_bars} bars')

    # --- data, features, labels ---------------------------------------------------------------------------
    t0 = time.time()
    minute_all = load_all(assets, years=years, data_dir=args.data_dir)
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
    log('class shares:\n' + rows.groupby('period')['label'].value_counts(normalize=True).unstack().round(3).to_string())

    y = to_class_index(rows['label'], lab.classes)
    parts = {p: (rows['period'] == p).to_numpy() for p in ('train', 'val', 'test')}
    t = rows.index.get_level_values('timestamp')
    val_grid = parts['val'] & (t == t.floor('15min'))  # early stopping on a 15-minute grid, to keep it fast
    X_tab = ds.features_at(rows)
    proba = {}

    # --- XGBoost --------------------------------------------------------------------------------------------
    t0 = time.time()
    xgb = fit_xgb(X_tab[parts['train']], y[parts['train']], X_tab[val_grid], y[val_grid],
                  path=out / 'xgb.json', n_estimators=args.xgb_trees)
    proba['xgb'] = {p: xgb.predict_proba(X_tab[parts[p]]) for p in ('val', 'test')}
    log(f'xgb: best iteration {xgb.best_iteration} ({time.time() - t0:.0f}s)')

    # --- Transformer ----------------------------------------------------------------------------------------
    X_all = torch.from_numpy(scale_features(ds.stacked_features(), X_tab[parts['train']])).to(device)
    del X_tab
    end = ds.global_pos(rows)
    windows = {p: WindowDataset(X_all, end[parts[p]], y[parts[p]], window_bars) for p in ('train', 'val', 'test')}
    train_ds, val_ds = windows['train'], windows['val']
    if args.max_train_rows and args.max_train_rows < len(train_ds):
        sample = np.sort(np.random.default_rng(0).choice(len(train_ds), args.max_train_rows, replace=False))
        train_ds = WindowDataset(X_all, train_ds.end[sample].cpu(), train_ds.y[sample].cpu(), window_bars)
    if args.quick:
        val_ds = WindowDataset(X_all, val_ds.end[::20].cpu(), val_ds.y[::20].cpu(), window_bars)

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
    proba['transformer'] = {p: predict_transformer(model, windows[p]) for p in ('val', 'test')}

    # --- Evaluation (test year once, models as selected on validation) ------------------------------------
    scorers = lab.scorers(ds, params, threshold=args.threshold)
    train_labels = rows.loc[parts['train'], 'label']
    fig, ax = plt.subplots(figsize=(12, 4))
    for period in ('val', 'test'):
        part = rows[parts[period]]
        table = [evaluate(n, part, p, lab.classes, scorers) for n, p in baselines(part, train_labels, lab.classes).items()]
        table += [evaluate(n, part, proba[n][period], lab.classes, scorers) for n in proba]
        table = pd.DataFrame(table)
        table.to_csv(out / f'results_{tag}_t{args.threshold}_{period}.csv')
        log(f'results {period}:\n{table.round(4).to_string()}')
        for n in proba:
            pnl, _ = barrier_pnl(part, proba[n][period], lab.classes, args.threshold, lab.horizon_bars(ds))
            ax.plot(pnl.cumsum(), label=f'{n} {period}')
    ax.set_ylabel('cumulative logreturn (barrier trades, no costs)')
    ax.legend()
    fig.savefig(out / f'pnl_{tag}_t{args.threshold}.png', dpi=120, bbox_inches='tight')
    log(f'done, outputs in {out}')


if __name__ == '__main__':
    main()
