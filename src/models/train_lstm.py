# src/models/train_lstm.py
import os
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def load_cfg():
    with open("src/config/config.yaml", "r") as f:
        return yaml.safe_load(f)

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

def create_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

def main():
    cfg = load_cfg()
    df = pd.read_parquet(cfg["data"]["processed_path"])
    target = cfg["data"]["target"]
    seq_len = cfg["training"]["lstm"]["seq_len"]
    epochs = cfg["training"]["lstm"]["epochs"]
    batch_size = cfg["training"]["lstm"]["batch_size"]
    model_dir = cfg["paths"]["models_dir"]
    os.makedirs(model_dir, exist_ok=True)

    X = df.drop(columns=[target]).values.astype(np.float32)
    y = df[target].values.astype(np.float32)

    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]

    X_seq, y_seq = create_sequences(X_train, y_train, seq_len)
    dataset = TensorDataset(torch.tensor(X_seq), torch.tensor(y_seq))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel(input_dim=X.shape[1]).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            optim.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(loader.dataset)
        print(f"Epoch {ep+1}/{epochs} - loss: {epoch_loss:.6f}")

    torch.save(model.state_dict(), os.path.join(model_dir, "lstm_model.pt"))
    print(f"Saved LSTM weights to {model_dir}/lstm_model.pt")

if __name__ == "__main__":
    main()
