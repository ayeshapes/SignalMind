"""Graph + GRU speed forecaster for METR-LA: 12 five-minute steps in, 12 out."""

import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from signalmind.config import load_config
from signalmind.deep import pick_device

DATA = Path('data/raw/metr_la')
STEPS = 12
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5


def load_adjacency(path):
    """Row-normalised adjacency with self loops. Only load a pickle you trust."""
    with path.open('rb') as handle:
        adj = pickle.load(handle, encoding='latin1')[2]
    adj = np.asarray(adj, dtype='float32') + np.eye(len(adj), dtype='float32')
    return torch.from_numpy(adj / adj.sum(axis=1, keepdims=True))


class GCNGRU(nn.Module):
    def __init__(self, adj, hidden=64):
        super().__init__()
        self.register_buffer('adj', adj)
        self.gcn = nn.Linear(1, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, STEPS)

    def forward(self, x):  # (batch, steps, nodes)
        batch, steps, nodes = x.shape
        mixed = torch.einsum('ij,btj->bti', self.adj, x)
        h = torch.relu(self.gcn(mixed.unsqueeze(-1)))
        h = h.permute(0, 2, 1, 3).reshape(batch * nodes, steps, -1)
        out = self.head(self.gru(h)[0][:, -1])
        return out.reshape(batch, nodes, STEPS).permute(0, 2, 1)


def windows(origins, inputs, targets):
    """Inputs ending at each origin and the STEPS targets after it."""
    rows = origins[:, None]
    return inputs[rows + np.arange(1 - STEPS, 1)], targets[rows + np.arange(1, STEPS + 1)]


def masked_mae(predicted, actual):
    mask = actual != 0  # zeros mark missing readings
    return (predicted - actual).abs()[mask].mean()


def predict(model, origins, inputs, targets, mean, std, device):
    model.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(origins), BATCH):
            x, _ = windows(origins[i : i + BATCH], inputs, targets)
            parts.append(model(torch.from_numpy(x).to(device)).cpu())
    return torch.cat(parts) * std + mean


def main():
    seed = load_config()['seed']
    torch.manual_seed(seed)
    speeds = pd.read_hdf(DATA / 'metr-la.h5').to_numpy(dtype='float32')
    speeds = np.nan_to_num(speeds)
    n = len(speeds)
    train_stop, val_stop = int(0.7 * n), int(0.8 * n)

    # Chronological split by target rows; every target of a window is in one split.
    train = np.arange(STEPS - 1, train_stop - STEPS)
    val = np.arange(train_stop - 1, val_stop - STEPS)
    test = np.arange(val_stop - 1, n - STEPS)

    observed = speeds[:train_stop][speeds[:train_stop] != 0]
    mean, std = float(observed.mean()), float(observed.std()) or 1.0
    inputs = np.where(speeds != 0, (speeds - mean) / std, 0).astype('float32')

    device = pick_device()
    model = GCNGRU(load_adjacency(DATA / 'adj_mx.pkl')).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    val_actual = torch.from_numpy(windows(val, inputs, speeds)[1])
    best, best_state, stale = float('inf'), None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(train)
        for i in range(0, len(order), BATCH):
            x, y = (
                torch.from_numpy(a).to(device)
                for a in windows(order[i : i + BATCH], inputs, speeds)
            )
            if not (y != 0).any():
                continue
            optimiser.zero_grad()
            masked_mae(model(x) * std + mean, y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()

        val_pred = predict(model, val, inputs, speeds, mean, std, device)
        score = masked_mae(val_pred, val_actual).item()
        print(f'epoch {epoch}: val MAE {score:.3f}')
        if score < best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    if best_state is None:
        raise SystemExit('validation MAE was never finite')
    model.load_state_dict(best_state)
    Path('models').mkdir(exist_ok=True)
    torch.save(
        {'state_dict': {k: v.cpu() for k, v in best_state.items()}, 'mean': mean, 'std': std},
        Path('models') / 'gcn_gru_metrla.pt',
    )

    predicted = predict(model, test, inputs, speeds, mean, std, device)
    actual = torch.from_numpy(windows(test, inputs, speeds)[1])
    # Repeat the last non-missing reading known at the origin.
    last = pd.DataFrame(speeds).replace(0, np.nan).ffill().fillna(mean).to_numpy('float32')
    repeat = torch.from_numpy(last[test])
    for minutes in (15, 30, 60):
        step = minutes // 5 - 1
        print(
            f'{minutes} min: GCN-GRU MAE {masked_mae(predicted[:, step], actual[:, step]):.3f}, '
            f'repeat-last MAE {masked_mae(repeat, actual[:, step]):.3f}'
        )


if __name__ == '__main__':
    main()
