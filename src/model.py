"""Melody similarity model (inspired by MelodySim, Lu et al. 2025, but our own design).

Input: cached MERT features of one 10 s window, shape (layers=13, frames, 768).

    LayerMix        learnable softmax weights over the 13 MERT layers
                    (MelodySim instead hard-codes layers 3, 6, 9, 12)
    Projection      768 -> hidden
    ConvBlocks      1D residual convolutions over time (with dropout)
    AttentionPool   learned weighted average over time (MelodySim uses plain averaging)
    Embedding       Linear -> L2-normalised vector (unit length)

PairHead scores two embeddings from [|a-b|, a*b] and outputs a logit.
Label convention for the whole project: 1 = similar melody, 0 = different.
Unlike MelodySim, the head is trained end-to-end with the encoder (no detach).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerMix(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(num_layers))

    def forward(self, x):                                  # x: (B, L, T, D)
        weights = torch.softmax(self.logits, dim=0)
        return torch.einsum('l,bltd->btd', weights, x)     # (B, T, D)


class ConvBlock(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1), nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 3, padding=1), nn.BatchNorm1d(channels))

    def forward(self, x):                                  # x: (B, C, T)
        return F.relu(x + self.net(x))


class AttentionPool(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.score = nn.Linear(channels, 1)

    def forward(self, x):                                  # x: (B, T, C)
        weights = torch.softmax(self.score(x), dim=1)      # (B, T, 1)
        return (weights * x).sum(dim=1)                    # (B, C)


class MelodyEncoder(nn.Module):
    def __init__(self, num_layers=13, mert_dim=768, hidden=256, emb_dim=128,
                 num_blocks=2, dropout=0.2):
        super().__init__()
        self.layer_mix = LayerMix(num_layers)
        self.proj = nn.Sequential(nn.LayerNorm(mert_dim), nn.Linear(mert_dim, hidden), nn.ReLU())
        self.blocks = nn.Sequential(*[ConvBlock(hidden, dropout) for _ in range(num_blocks)])
        self.pool = AttentionPool(hidden)
        self.out = nn.Linear(hidden, emb_dim)

    def forward(self, x):                                  # x: (B, L, T, D)
        h = self.proj(self.layer_mix(x.float()))           # (B, T, hidden)
        h = self.blocks(h.transpose(1, 2)).transpose(1, 2)
        return F.normalize(self.out(self.pool(h)), dim=-1) # (B, emb_dim), unit length


class PairHead(nn.Module):
    def __init__(self, emb_dim=128, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * emb_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))

    def forward(self, a, b):
        return self.net(torch.cat([(a - b).abs(), a * b], dim=-1)).squeeze(-1)  # logit


class MelodySimilarityModel(nn.Module):
    def __init__(self, **encoder_kwargs):
        super().__init__()
        self.encoder = MelodyEncoder(**encoder_kwargs)
        self.head = PairHead(self.encoder.out.out_features)

    def forward(self, xa, xb):
        """Logit that windows xa and xb share a melody (apply sigmoid for a probability)."""
        return self.head(self.encoder(xa), self.encoder(xb))

    @torch.no_grad()
    def clip_score(self, windows_a, windows_b):
        """Similarity of two clips, each given as (num_windows, L, T, D).
        Scores every window pair and returns the max, i.e. the best-matching section."""
        ea, eb = self.encoder(windows_a), self.encoder(windows_b)
        n, m = len(ea), len(eb)
        logits = self.head(ea.repeat_interleave(m, 0), eb.repeat(n, 1)).view(n, m)
        return torch.sigmoid(logits).max().item()
