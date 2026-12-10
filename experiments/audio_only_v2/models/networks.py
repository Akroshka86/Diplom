"""Stride-one temporal encoders with target-conditioned pooling."""
import math
import numpy as np
import torch
from torch import nn


class Pool(nn.Module):
    def __init__(self, width, mode):
        super().__init__()
        if mode not in ('mean', 'center', 'attention'):
            raise ValueError(mode)
        self.mode = mode
        if mode == 'attention':
            self.key = nn.Linear(width, width, bias=False)
            self.query = nn.Linear(width, width, bias=False)
            self.score = nn.Linear(width, 1, bias=False)
            self.relative = nn.Linear(2, width, bias=False)

    def forward(self, sequence):
        center = sequence.shape[1] // 2
        if self.mode == 'mean':
            return sequence.mean(1)
        if self.mode == 'center':
            return sequence[:, center]
        offsets = (torch.arange(sequence.shape[1], device=sequence.device, dtype=sequence.dtype)-center) / max(center, 1)
        relative = torch.stack((offsets, offsets.abs()), dim=-1)
        energy = self.score(torch.tanh(self.key(sequence) + self.query(sequence[:, center:center+1]) + self.relative(relative))).squeeze(-1)
        return (sequence * energy.softmax(1).unsqueeze(-1)).sum(1)


class Network(nn.Module):
    def __init__(self, config, dim, classes):
        super().__init__()
        width, hidden, dropout = config['width'], config['hidden'], config['dropout']
        self.architecture = config['architecture']
        if self.architecture not in ('M2', 'M3', 'M4', 'M5'):
            raise ValueError('Neural model required')
        self.conv = nn.Sequential(nn.Conv1d(dim, width, 3, padding=1), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Conv1d(width, width, 3, padding=1), nn.ReLU())
        out = width
        if self.architecture in ('M3', 'M5'):
            self.sequence = nn.LSTM(width, hidden, batch_first=True, bidirectional=True)
            out = 2 * hidden
        elif self.architecture == 'M4':
            if width % 2 or width % config['attention_heads']:
                raise ValueError('Transformer width must be even and divisible by heads')
            layer = nn.TransformerEncoderLayer(width, config['attention_heads'], width*2, dropout=dropout, batch_first=True)
            self.sequence = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.pool = Pool(out, config['pooling'])
        self.output = nn.Linear(out, classes)

    def encode(self, x):
        if x.ndim != 3 or x.shape[1] % 2 != 1:
            raise ValueError('Expected B x odd_time x features; a unique center is required')
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        if self.architecture in ('M3', 'M5'):
            z, _ = self.sequence(z)
        elif self.architecture == 'M4':
            pos = torch.arange(z.shape[1], device=z.device, dtype=torch.float32) - z.shape[1]//2
            rates = torch.exp(torch.arange(0, z.shape[2], 2, device=z.device) * (-math.log(10000)/z.shape[2]))
            pe = torch.zeros(z.shape[1], z.shape[2], device=z.device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(pos[:, None]*rates)
            pe[:, 1::2] = torch.cos(pos[:, None]*rates)
            z = self.sequence(z + pe.to(z.dtype))
        return z

    def forward(self, x):
        return self.output(self.pool(self.encode(x)))


def forest_features(windows):
    return np.concatenate([windows.mean(1), windows.std(1), windows[:, windows.shape[1]//2],
                           windows[:, -1]-windows[:, 0]], axis=1)
