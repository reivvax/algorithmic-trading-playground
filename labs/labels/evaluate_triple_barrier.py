"""Score every trained model in a run's output folder for several thresholds and costs. Reads only what
train_triple_barrier.py saved (dataset.json, labeling_params.json, rows.pkl, predictions/*.pkl), so it takes
seconds and needs no GPU.

    uv run python evaluate_triple_barrier.py long --threshold 0 0.1 0.2 --cost 0 2 5    # "out" of a config run
    uv run python evaluate_triple_barrier.py --out runs/tb_5min                         # or a folder directly

--cost: basis points per round trip (entry + exit), paid by every trade taken.
Outputs: results_val.csv, results_test.csv (rows: cost x threshold x model, baselines included),
pnl_c<cost>_t<threshold>_<period>.png (cumulative net PnL of every model). Look at the test year once.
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
from run_config import DEFAULT_CONFIG, load_run  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run', nargs='?', help='run name in the config (its "out" folder is evaluated)')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--out', type=Path, help='evaluate this folder instead of a config run')
    p.add_argument('--threshold', type=float, nargs='+', default=[0.0], help='min P(up) - P(down) to take a position')
    p.add_argument('--cost', type=float, nargs='+', default=[0.0], help='bps per round trip, paid by every trade')
    p.add_argument('--models', nargs='*', default=None, help='prediction file names to score (default: all)')
    return p.parse_args()


def main():
    args = parse_args()
    if (args.run is None) == (args.out is None):
        raise SystemExit('give a run name or --out')
    out = args.out or load_run(args.config, args.run).out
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
        for cost in args.cost:
            for th in args.threshold:
                scorers = lab.scorers(cfg['rule'], params, threshold=th, cost=cost)
                tables[cost, th] = pd.DataFrame([evaluate(n, part, p, lab.classes, scorers)
                                                 for n, p in candidates.items()])
        table = pd.concat(tables, names=['cost', 'threshold', 'model'])
        table.to_csv(out / f'results_{period}.csv')
        print(f'\nresults {period}:\n{table.round(4).to_string()}')

        for cost in args.cost:
            for th in args.threshold:
                fig, ax = plt.subplots(figsize=(12, 4))
                for name in preds:
                    pnl, _ = barrier_pnl(part, candidates[name], lab.classes, th, lab.horizon_bars(cfg['rule']), cost)
                    ax.plot(pnl.cumsum(), label=name)
                ax.set_title(f'{period}, threshold {th}, cost {cost} bps')
                ax.set_ylabel('cumulative net logreturn (barrier trades)')
                ax.legend(fontsize=7)
                fig.savefig(out / f'pnl_c{cost}_t{th}_{period}.png', dpi=120, bbox_inches='tight')
                plt.close(fig)


if __name__ == '__main__':
    main()
