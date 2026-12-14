"""Feed-forward network for next-snapshot option price change."""
from __future__ import annotations

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.net(x)


class OptionNet(nn.Module):
    """MLP over standardized numeric features plus a learned ticker embedding."""

    def __init__(self, n_features: int, n_tickers: int, width: int = 256,
                 depth: int = 4, emb_dim: int = 8, dropout: float = 0.1):
        super().__init__()
        self.ticker_emb = nn.Embedding(n_tickers, emb_dim)
        self.inp = nn.Linear(n_features + emb_dim, width)
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        # Start at zero output = exactly the Black-Scholes baseline.
        nn.init.zeros_(self.head[1].weight)
        nn.init.zeros_(self.head[1].bias)

    def forward(self, x: torch.Tensor, ticker: torch.Tensor) -> torch.Tensor:
        # Ticker id -1 = a stock never seen in training: use the average embedding.
        emb = self.ticker_emb(ticker.clamp(min=0))
        emb = torch.where((ticker < 0)[:, None], self.ticker_emb.weight.mean(0), emb)
        h = torch.cat([x, emb], dim=1)
        h = self.blocks(self.inp(h))
        return self.head(h).squeeze(1)
