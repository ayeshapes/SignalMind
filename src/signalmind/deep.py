"""Sequence models: 168 past hours in, the next 24 hours of volume out."""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

LOOKBACK = 168
HORIZON = 24
CHANNELS = (
    'traffic_volume',
    'temp_c',
    'rain_1h',
    'snow_1h',
    'clouds_all',
    'is_holiday',
    'hour_sin',
    'hour_cos',
    'day_of_week_sin',
    'day_of_week_cos',
)
N_CHANNELS = len(CHANNELS)


def channel_frame(df):
    """One column per channel, in CHANNELS order."""
    hour = 2 * np.pi * df.index.hour.to_numpy() / 24
    day = 2 * np.pi * df.index.day_of_week.to_numpy() / 7
    frame = df.assign(
        hour_sin=np.sin(hour),
        hour_cos=np.cos(hour),
        day_of_week_sin=np.sin(day),
        day_of_week_cos=np.cos(day),
    )
    return frame[list(CHANNELS)].astype('float32')


def make_windows(df, train_end, val_end, lookback=LOOKBACK, horizon=HORIZON):
    """Return (splits, scaler).

    splits maps train, val and test to (X, y, origins), with X and y scaled. A window
    belongs to a split only if all its targets do. scaler holds the training mean and
    std of each channel; channel 0 is the target.
    """
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    frame = channel_frame(df)
    train_rows = frame[frame.index <= train_end]
    mean = train_rows.mean().to_numpy()
    std = train_rows.std().to_numpy()
    std = np.where(std > 0, std, 1.0)
    values = ((frame.to_numpy() - mean) / std).astype('float32')

    view = np.lib.stride_tricks.sliding_window_view
    inputs = view(values, lookback, axis=0)[:-horizon].transpose(0, 2, 1)
    targets = view(values[lookback:, 0], horizon)
    origins = df.index[lookback - 1 : len(df) - horizon]
    complete = ~np.isnan(inputs).any(axis=(1, 2)) & ~np.isnan(targets).any(axis=1)

    first = origins + pd.Timedelta(hours=1)
    last = origins + pd.Timedelta(hours=horizon)
    masks = {
        'train': last <= train_end,
        'val': (first > train_end) & (last <= val_end),
        'test': first > val_end,
    }
    splits = {
        name: (inputs[m & complete], targets[m & complete], origins[m & complete])
        for name, m in masks.items()
    }
    return splits, {'mean': mean, 'std': std}


class LSTMForecaster(nn.Module):
    def __init__(self, n_in=N_CHANNELS, hidden=128, layers=2, dropout=0.2, horizon=HORIZON):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TransformerForecaster(nn.Module):
    def __init__(
        self, n_in=N_CHANNELS, d_model=64, heads=4, layers=2, dropout=0.1, horizon=HORIZON
    ):
        super().__init__()
        self.proj = nn.Linear(n_in, d_model)
        self.position = nn.Parameter(torch.randn(1, LOOKBACK, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x):
        encoded = self.encoder(self.proj(x) + self.position[:, : x.shape[1]])
        return self.head(encoded[:, -1])


def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _batch(array, rows, device):
    return torch.from_numpy(np.array(array[rows])).to(device)


def predict(model, X, device=None, batch_size=512):
    """Scaled predictions with shape (len(X), horizon)."""
    device = device or pick_device()
    model.to(device).eval()
    with torch.no_grad():
        parts = [
            model(_batch(X, slice(i, i + batch_size), device)).cpu().numpy()
            for i in range(0, len(X), batch_size)
        ]
    return np.concatenate(parts)


def train_model(
    model, train, val, epochs=40, lr=1e-3, batch_size=256, patience=6, seed=42, device=None
):
    """Train on (X, y), keep the weights with the best validation L1 loss."""
    torch.manual_seed(seed)
    device = device or pick_device()
    model.to(device)
    X, y = train[0], train[1]
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=2)
    loss_fn = nn.L1Loss()
    rng = np.random.default_rng(seed)
    best_loss, best_state, stale = float('inf'), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(X))  # shuffles within the training period only
        for i in range(0, len(order), batch_size):
            rows = order[i : i + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(_batch(X, rows, device)), _batch(y, rows, device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

        val_loss = float(np.mean(np.abs(predict(model, val[0], device) - val[1])))
        scheduler.step(val_loss)
        print(f'epoch {epoch}: val L1 {val_loss:.4f}')
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is None:
        raise RuntimeError('validation loss was never finite')
    model.load_state_dict(best_state)
    return model
