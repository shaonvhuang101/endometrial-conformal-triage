"""Attention-based multiple-instance learning aggregators with multi-task heads.

A slide is a bag of patch feature vectors (N, D). We pool them into one slide
embedding with gated attention (ABMIL; Ilse et al., 2018) or a transformer
(TransMIL; Shao et al., 2021), then attach three heads:
    subtype : 4-class ProMisE (POLE / MMRd / p53abn / NSMP)
    msi     : binary MSI-high
    p53     : binary TP53-mut / p53abn
The shared trunk is the multi-task representation; attention weights give the
interpretability heatmaps.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedAttention(nn.Module):
    """Ilse et al. gated attention pooling. Returns (slide_emb, attn_weights)."""

    def __init__(self, dim, hidden=256, dropout=0.25):
        super().__init__()
        self.V = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(dropout))
        self.U = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), nn.Dropout(dropout))
        self.w = nn.Linear(hidden, 1)

    def forward(self, h):                      # h: (N, dim)
        a = self.w(self.V(h) * self.U(h))      # (N, 1)
        a = torch.softmax(a, dim=0)            # attention over patches
        z = (a * h).sum(dim=0, keepdim=True)   # (1, dim)
        return z, a.squeeze(-1)


class ABMIL(nn.Module):
    def __init__(self, in_dim, hidden=512, attn_hidden=256, dropout=0.25,
                 n_subtype=4):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                  nn.Dropout(dropout))
        self.attn = GatedAttention(hidden, attn_hidden, dropout)
        self.head_subtype = nn.Linear(hidden, n_subtype)
        self.head_msi = nn.Linear(hidden, 2)
        self.head_p53 = nn.Linear(hidden, 2)

    def forward(self, x):                      # x: (N, in_dim)
        h = self.proj(x)
        z, attn = self.attn(h)                 # (1, hidden)
        return {
            "subtype": self.head_subtype(z),   # (1, 4)
            "msi": self.head_msi(z),           # (1, 2)
            "p53": self.head_p53(z),           # (1, 2)
            "attn": attn,                      # (N,)
            "embedding": z,
        }


class TransMIL(nn.Module):
    """Lightweight transformer aggregator (CLS-token pooling)."""

    def __init__(self, in_dim, hidden=512, heads=8, layers=2, dropout=0.25,
                 n_subtype=4, max_tokens=4096):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden)
        self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout,
                                         batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(hidden)
        self.head_subtype = nn.Linear(hidden, n_subtype)
        self.head_msi = nn.Linear(hidden, 2)
        self.head_p53 = nn.Linear(hidden, 2)
        self.max_tokens = max_tokens

    def forward(self, x):                      # x: (N, in_dim)
        if x.shape[0] > self.max_tokens:       # subsample very large bags
            idx = torch.randperm(x.shape[0], device=x.device)[: self.max_tokens]
            x = x[idx]
        h = self.proj(x).unsqueeze(0)          # (1, N, hidden)
        h = torch.cat([self.cls.expand(1, -1, -1), h], dim=1)
        h = self.encoder(h)
        z = self.norm(h[:, 0])                 # (1, hidden) CLS token
        # crude per-patch attention proxy: cosine sim to CLS
        attn = F.softmax(h[0, 1:] @ z.squeeze(0), dim=0)
        return {
            "subtype": self.head_subtype(z),
            "msi": self.head_msi(z),
            "p53": self.head_p53(z),
            "attn": attn,
            "embedding": z,
        }


def build_mil(name, in_dim, n_subtype=4):
    name = name.lower()
    if name == "abmil":
        return ABMIL(in_dim, n_subtype=n_subtype)
    if name == "transmil":
        return TransMIL(in_dim, n_subtype=n_subtype)
    raise ValueError(f"unknown MIL {name!r} (abmil|transmil)")
