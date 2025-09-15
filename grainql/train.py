import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from .models import LSTMModel, SimpleTransformer
import torch.nn as nn

def create_dataset(series: pd.Series, window:int=30):
    arr = series.values.astype('float32')
    X, y = [], []
    for i in range(len(arr)-window):
        X.append(arr[i:i+window])
        y.append(arr[i+window])
    X = np.array(X); y = np.array(y)
    return X, y

def train_and_forecast(series: pd.Series, model_type='lstm', window=30, epochs=20, device='cpu'):
    X, y = create_dataset(series, window)
    if len(X)==0:
        raise ValueError('Series too short for given window')
    X_t = torch.tensor(X).unsqueeze(-1)  # B,seq,1
    y_t = torch.tensor(y).unsqueeze(-1)
    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    if model_type=='lstm':
        model = LSTMModel()
    else:
        model = SimpleTransformer()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    model.train()
    for ep in range(epochs):
        epoch_loss = 0.0
        for bx, by in loader:
            bx = bx.to(device); by = by.to(device)
            opt.zero_grad()
            out = model(bx)
            loss = loss_fn(out, by)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()*bx.size(0)
        epoch_loss /= len(ds)
        if (ep+1)%5==0 or ep==0:
            print(f'Epoch {ep+1}/{epochs} loss={epoch_loss:.4f}')
    # forecast next window days iteratively
    model.eval()
    preds = []
    with torch.no_grad():
        inp = X_t[-1:].to(device)
        for _ in range(window):
            out = model(inp).cpu().numpy().reshape(-1)
            preds.append(float(out[0]))
            new = torch.tensor(out, dtype=torch.float32).reshape(1,1,1)
            inp = torch.cat([inp[:,1:,:], new], dim=1)
    return model, preds
