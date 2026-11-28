"""Score every trained model in --out for one or more thresholds. Reads only what train_triple_barrier.py saved
(dataset.json, labeling_params.json, rows.pkl, predictions/*.pkl), so it takes seconds and needs no GPU.

    uv run python evaluate_triple_barrier.py --out runs/tb_5min --threshold 0 0.05 0.1 0.2

Outputs: results_val.csv, results_test.csv (rows: threshold x model, baselines included),
pnl_t<threshold>_<period>.png (cumulative PnL of every model). The test year is meant to be looked at once.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # labs/: metrics

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from evaluation import barrier_pnl, baselines, evaluate  # noqa: E402
from labeling import TripleBarrier  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--threshold', type=float, nargs='+', default=[0.0], help='min P(up) - P(down) to take a position')
    p.add_argument('--models', nargs='*', default=None, help='prediction file names to score (default: all)')
    return p.parse_args()


def main():
    args = parse_args()
    out = args.out
    cfg = json.loads((out / 'dataset.json').read_text())
    params = json.loads((out / 'labeling_params.json').read_text())
    lab = TripleBarrier(cfg['horizon'])
    rows = pd.read_pickle(out / 'rows.pkl')
    files = sorted((out / 'predictions').glob('*.pkl'))
    preds = {f.stem: pd.read_pickle(f) for f in files if args.models is None or f.stem in args.models}
    print(f"{cfg} | {params} | models: {', '.join(preds)}")

    train_labels = rows.loc[rows['period'] == 'train', 'label']
    pd.set_option('display.width', 250)
    for period in ('val', 'test'):
        part = rows[rows['period'] == period]
        # models with longer windows skip more warm-up rows: score everything on the rows all models predicted
        common = part.index
        for p in preds.values():
            common = common[common.isin(p.index)]
        print(f'{period}: scoring {len(common):,} of {len(part):,} rows (present in every model)')
        part = part.loc[common]
        candidates = baselines(part, train_labels, lab.classes)
        candidates |= {name: p.loc[part.index, lab.classes].to_numpy() for name, p in preds.items()}
        tables = {}
        for th in args.threshold:
            scorers = lab.scorers(cfg['rule'], params, threshold=th)
            tables[th] = pd.DataFrame([evaluate(n, part, p, lab.classes, scorers) for n, p in candidates.items()])
        table = pd.concat(tables, names=['threshold', 'model'])
        table.to_csv(out / f'results_{period}.csv')
        print(f'\nresults {period}:\n{table.round(4).to_string()}')

        for th in args.threshold:
            fig, ax = plt.subplots(figsize=(12, 4))
            for name in preds:
                pnl, _ = barrier_pnl(part, candidates[name], lab.classes, th, lab.horizon_bars(cfg['rule']))
                ax.plot(pnl.cumsum(), label=name)
            ax.set_title(f'{period}, threshold {th}')
            ax.set_ylabel('cumulative logreturn (barrier trades, no costs)')
            ax.legend(fontsize=7)
            fig.savefig(out / f'pnl_t{th}_{period}.png', dpi=120, bbox_inches='tight')
            plt.close(fig)


if __name__ == '__main__':
    main()
