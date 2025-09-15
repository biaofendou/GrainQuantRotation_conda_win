import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class SimpleTransformer(nn.Module):
    def __init__(self, input_size=1, d_model=64, nhead=4, nlayers=2, output_size=1):
        super().__init__()
        self.embed = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, output_size)
    def forward(self, x):
        # x: batch, seq, dim
        x = self.embed(x)  # batch, seq, d_model
        x = x.permute(1,0,2)  # seq, batch, d_model
        x = self.transformer(x)
        x = x.permute(1,2,0)  # batch, d_model, seq
        x = self.pool(x).squeeze(-1)
        return self.fc(x)
