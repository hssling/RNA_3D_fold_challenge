from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


class EGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, edge_feat_dim: int = 0):
        super().__init__()
        edge_in_dim = hidden_dim * 2 + 1 + edge_feat_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index
        x_ij = x[src] - x[dst]
        dist2 = (x_ij ** 2).sum(dim=-1, keepdim=True)
        if edge_attr is None:
            edge_attr = torch.zeros((dist2.shape[0], 0), device=dist2.device)
        m_ij = self.edge_mlp(torch.cat([h[src], h[dst], dist2, edge_attr], dim=-1))

        gate = self.coord_mlp(m_ij)
        dx = x_ij * gate
        x_update = torch.zeros_like(x)
        x_update.index_add_(0, src, dx)
        x = x + x_update / (1.0 + x_update.abs().mean().clamp(min=1e-6))

        m_agg = torch.zeros_like(h)
        m_agg.index_add_(0, src, m_ij)
        h = self.norm(h + self.node_mlp(torch.cat([h, m_agg], dim=-1)))
        return h, x


@dataclass
class EGNNConfig:
    hidden_dim: int = 128
    num_layers: int = 6
    dropout: float = 0.1
    extra_feat_dim: Optional[int] = None
    edge_type_count: int = 1
    edge_type_dim: int = 16
    distance_head: bool = False


class EGNNModel(nn.Module):
    def __init__(self, config: EGNNConfig, vocab_size: int = 4):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(vocab_size, config.hidden_dim)
        self.pos_proj = nn.Linear(1, config.hidden_dim)
        self.extra_proj = None
        if config.extra_feat_dim:
            self.extra_proj = nn.Linear(config.extra_feat_dim, config.hidden_dim)
        self.edge_type_embed = None
        edge_feat_dim = 0
        if config.edge_type_count > 1:
            self.edge_type_embed = nn.Embedding(config.edge_type_count, config.edge_type_dim)
            edge_feat_dim = config.edge_type_dim
        self.distance_head = None
        if getattr(config, "distance_head", False):
            self.distance_head = nn.Sequential(
                nn.Linear(config.hidden_dim * 2, config.hidden_dim),
                nn.SiLU(),
                nn.Linear(config.hidden_dim, 1),
                nn.Softplus(),
            )
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [EGNNLayer(config.hidden_dim, edge_feat_dim=edge_feat_dim) for _ in range(config.num_layers)]
        )
        self.out_norm = nn.LayerNorm(config.hidden_dim)

    def forward(
        self,
        seq_idx: torch.Tensor,
        x_init: torch.Tensor,
        edge_index: torch.Tensor,
        pos: Optional[torch.Tensor] = None,
        node_features: Optional[torch.Tensor] = None,
        edge_types: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        if pos is None:
            pos = torch.arange(seq_idx.shape[0], device=seq_idx.device, dtype=torch.float32).unsqueeze(-1)
        h = self.embed(seq_idx)
        if node_features is not None:
            if self.extra_proj is None:
                raise ValueError("extra_feat_dim must be set when using node_features")
            h = h + self.extra_proj(node_features)
        h = h + self.pos_proj(pos)
        h = self.dropout(h)
        x = x_init
        edge_attr = None
        if self.edge_type_embed is not None:
            if edge_types is None:
                edge_types = torch.zeros(edge_index.shape[1], dtype=torch.long, device=edge_index.device)
            edge_attr = self.edge_type_embed(edge_types)
        for layer in self.layers:
            h, x = layer(h, x, edge_index, edge_attr=edge_attr)
        _ = self.out_norm(h)
        if return_embeddings:
            return x, h
        return x

    def predict_distances(self, h: torch.Tensor, pair_index: torch.Tensor) -> torch.Tensor:
        if self.distance_head is None:
            raise ValueError("distance_head is not enabled for this model")
        src, dst = pair_index
        feat = torch.cat([h[src], h[dst]], dim=-1)
        return self.distance_head(feat).squeeze(-1)
