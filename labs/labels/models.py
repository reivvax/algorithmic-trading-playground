"""Models: XGBoost (tabular, current row) and a small transformer over a window of past rows."""

import numpy as np
import torch
from torch import nn
from xgboost import XGBClassifier


def make_xgb(n_estimators=1000, device='cpu', **overrides):
    params = dict(
        objective='multi:softprob', n_estimators=n_estimators, learning_rate=0.05, max_depth=4,
        min_child_weight=200, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        tree_method='hist', device=device, n_jobs=-1, random_state=0, eval_metric='mlogloss',
    )
    return XGBClassifier(**(params | overrides))


class BarTransformer(nn.Module):
    """[batch, window, n_features] -> [batch, n_classes] logits, read from the last (current) bar."""

    def __init__(self, n_features, n_classes, window, d_model=64, n_heads=4, n_layers=2, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 2 * d_model
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, window, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):
        h = self.encoder(self.inp(x) + self.pos)
        return self.head(self.norm(h[:, -1]))


class WindowDataset:
    """Windows cut on the fly from one stacked feature matrix (kept on the training device).

    X: float tensor [n_total_bars, F]; end: global position of each sample's current bar; y: class index.
    Sample i is X[end[i] - window + 1 : end[i] + 1].
    """

    def __init__(self, X, end, y, window):
        self.X, self.window = X, window
        self.end = torch.as_tensor(np.asarray(end), dtype=torch.long, device=X.device)
        self.y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=X.device)
        self.offsets = torch.arange(-window + 1, 1, device=X.device)

    def __len__(self):
        return len(self.end)

    def batch(self, idx):
        idx = idx.to(self.X.device)
        return self.X[self.end[idx, None] + self.offsets], self.y[idx]


def scale_features(X, train_rows_X, clip=5.0):
    """z-score with the mean/std of the training rows, clip, NaN -> 0. Returns float32."""
    mean = np.nanmean(train_rows_X, axis=0)
    std = np.nanstd(train_rows_X, axis=0)
    std[~(std > 0)] = 1.0
    return np.nan_to_num(np.clip((X - mean) / std, -clip, clip)).astype(np.float32)
