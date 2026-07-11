"""
model.py
--------
CNN-BiLSTM hybrid for speech emotion recognition.

Input shape:  (batch, 1, T, C)   where T = frames, C = feature coeffs
Pipeline:
    conv blocks (conv2d + BN + ReLU + maxpool) over (T, C)
        -> collapse the frequency/coeff axis
        -> sequence of shape (batch, T', conv_channels)
    BiLSTM over the T' sequence
        -> take the final hidden state (concat of both directions)
    FC + dropout + softmax (logits; use CrossEntropyLoss which applies
    log-softmax internally, so the model returns raw logits)
"""
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    n_classes: int = 4
    conv_channels: List[int] = field(default_factory=lambda: [16, 32, 64])
    conv_kernel: int = 3
    pool_kernel: int = 2
    lstm_hidden: int = 128
    lstm_layers: int = 1
    bidirectional: bool = True
    dropout: float = 0.3
    fc_hidden: int = 128


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, pool):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
        )

    def forward(self, x):
        return self.net(x)


class CNNBiLSTM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        channels = [1] + list(cfg.conv_channels)
        self.conv_blocks = nn.ModuleList([
            ConvBlock(channels[i], channels[i + 1], cfg.conv_kernel, cfg.pool_kernel)
            for i in range(len(cfg.conv_channels))
        ])

        # After N pool layers with pool_kernel=2, the "coeff" (freq) axis is
        # divided by 2**N. We compute the LSTM input size lazily on first
        # forward pass to avoid hardcoding the feature-dim assumption.
        self._lstm_input_size = None
        self.lstm = None
        self.n_directions = 2 if cfg.bidirectional else 1

        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = None  # built lazily too, since it depends on lstm output size

    def _build_lazy_layers(self, conv_out_channels: int, coeff_dim_after_conv: int, device):
        lstm_input_size = conv_out_channels * coeff_dim_after_conv
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=self.cfg.lstm_hidden,
            num_layers=self.cfg.lstm_layers,
            batch_first=True,
            bidirectional=self.cfg.bidirectional,
            dropout=self.cfg.dropout if self.cfg.lstm_layers > 1 else 0.0,
        ).to(device)

        fc_in = self.cfg.lstm_hidden * self.n_directions
        self.fc = nn.Sequential(
            nn.Linear(fc_in, self.cfg.fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.fc_hidden, self.cfg.n_classes),
        ).to(device)

    def forward(self, x):
        # x: (batch, 1, T, C)
        for block in self.conv_blocks:
            x = block(x)
        # x: (batch, ch_out, T', C')
        b, ch, t, c = x.shape

        if self.lstm is None:
            self._build_lazy_layers(ch, c, x.device)

        x = x.permute(0, 2, 1, 3).reshape(b, t, ch * c)  # (batch, T', ch*C')
        out, (h_n, _) = self.lstm(x)

        if self.cfg.bidirectional:
            # h_n shape: (num_layers*2, batch, hidden) -> take last layer, both dirs
            h_fwd = h_n[-2]
            h_bwd = h_n[-1]
            h = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            h = h_n[-1]

        h = self.dropout(h)
        logits = self.fc(h)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, input_shape=(2, 1, 300, 39)):
    """Runs a dummy forward pass (which also triggers lazy layer build) and
    prints a parameter count / shape summary."""
    device = next(model.parameters(), torch.tensor(0.0)).device if any(True for _ in model.parameters()) else "cpu"
    dummy = torch.randn(*input_shape)
    out = model(dummy)
    print(f"Input shape:  {tuple(dummy.shape)}")
    print(f"Output shape: {tuple(out.shape)}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    return out
