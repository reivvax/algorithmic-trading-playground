"""Training: label-agnostic (inputs are features and class indices 0 … K-1).

fit_transformer() checkpoints to run_dir/last.pt (every epoch and every `checkpoint_minutes`) and resumes from it,
so a killed process continues where it stopped. best.pt holds the weights with the lowest validation loss.
"""

import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from models import make_xgb


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# --- XGBoost ---------------------------------------------------------------------------------------------


def fit_xgb(X_train, y_train, X_val, y_val, path=None, early_stopping_rounds=50, **params):
    """Fit with early stopping on (X_val, y_val); loads `path` instead if it exists, saves to it after fitting.

    Runs on CPU: the project uses `xgboost-cpu` (the GPU xgboost wheels need CUDA 13, the remote driver is 12.4).
    """
    model = make_xgb(device='cpu', early_stopping_rounds=early_stopping_rounds, **params)
    if path is not None and Path(path).exists():
        model.load_model(path)
        return model
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    if path is not None:
        model.save_model(path)
    return model


# --- Transformer -----------------------------------------------------------------------------------------


def _save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)  # atomic: a kill mid-write leaves the previous checkpoint intact


@torch.no_grad()
def predict_transformer(model, ds, batch_size=4096):
    """Class probabilities [len(ds), K] as numpy."""
    model.eval()
    use_amp = ds.X.device.type == 'cuda'
    out = []
    for s in range(0, len(ds), batch_size):
        xb, _ = ds.batch(torch.arange(s, min(s + batch_size, len(ds))))
        with torch.autocast(ds.X.device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
        out.append(torch.softmax(logits.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def _val_metrics(model, ds):
    proba = predict_transformer(model, ds)
    y = ds.y.cpu().numpy()
    loss = -np.log(np.clip(proba[np.arange(len(y)), y], 1e-7, 1)).mean()
    return float(loss), float((proba.argmax(axis=1) == y).mean())


def fit_transformer(model, train, val, run_dir, epochs=20, batch_size=1024, lr=3e-4, weight_decay=0.01,
                    patience=3, checkpoint_minutes=10, seed=0, stop_after_steps=None, log=print):
    """Train with cross-entropy, early stopping on validation loss. Resumes from run_dir/last.pt if present.

    stop_after_steps: return after that many optimizer steps in this call (checkpoint saved first);
    used to simulate a killed process.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    last, best = run_dir / 'last.pt', run_dir / 'best.pt'
    device = train.X.device
    use_amp = device.type == 'cuda'
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    state = {'epoch': 0, 'step': 0, 'best_val': math.inf, 'bad_epochs': 0}

    def save_last():
        _save({'model': model.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'state': state,
               'rng': torch.get_rng_state(),
               'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, last)

    if last.exists():
        ckpt = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        opt.load_state_dict(ckpt['opt'])
        scaler.load_state_dict(ckpt['scaler'])
        state = ckpt['state']
        # map_location moved every tensor to `device`; RNG states must be CPU ByteTensors
        torch.set_rng_state(ckpt['rng'].cpu())
        if ckpt['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['cuda_rng']])
        log(f"resumed from {last}: epoch {state['epoch']}, step {state['step']}")

    n_batches = math.ceil(len(train) / batch_size)
    steps_this_call, last_save = 0, time.time()
    while state['epoch'] < epochs and state['bad_epochs'] < patience:
        t0 = time.time()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + state['epoch']))
        model.train()
        loss_sum, loss_n = 0.0, 0
        for step in range(state['step'], n_batches):
            xb, yb = train.batch(order[step * batch_size:(step + 1) * batch_size])
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum, loss_n = loss_sum + loss.item(), loss_n + 1
            state['step'] = step + 1
            steps_this_call += 1
            if time.time() - last_save > checkpoint_minutes * 60:
                save_last()
                last_save = time.time()
            if stop_after_steps is not None and steps_this_call >= stop_after_steps:
                save_last()
                return model

        val_loss, val_acc = _val_metrics(model, val)
        if val_loss < state['best_val']:
            state['best_val'], state['bad_epochs'] = val_loss, 0
            _save(model.state_dict(), best)
        else:
            state['bad_epochs'] += 1
        row = {'epoch': state['epoch'], 'train_loss': loss_sum / max(loss_n, 1), 'val_loss': val_loss,
               'val_acc': val_acc, 'seconds': round(time.time() - t0, 1)}
        state['epoch'], state['step'] = state['epoch'] + 1, 0
        save_last()
        last_save = time.time()
        log(' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()))
        log_path = run_dir / 'log.csv'
        with open(log_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    if best.exists():
        model.load_state_dict(torch.load(best, map_location=device))
    return model
