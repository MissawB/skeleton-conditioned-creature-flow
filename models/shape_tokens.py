"""
Shape tokens: K learned queries read the whole cloud (2048 points) by cross-attention, so that parts without bones
(wings, antennae, the corners of a cubic head) keep a place in the code instead of being averaged into 64 numbers.
"""
import math
import torch
import torch.nn as nn

class _TokenLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm_self, self.norm_ffn = (nn.LayerNorm(dim) for _ in range(4))
        self.cross = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        kv = self.norm_kv(feat)
        q = q + self.cross(self.norm_q(q), kv, kv, need_weights=False)[0]
        s = self.norm_self(q)
        q = q + self.self_attn(s, s, s, need_weights=False)[0]
        return q + self.ffn(self.norm_ffn(q))

class ShapeTokenEncoder(nn.Module):
    def __init__(self, num_tokens: int = 32, token_dim: int = 128, hidden_dim: int = 256, num_points: int = 2048,
                 num_layers: int = 2, num_heads: int = 4, num_freqs: int = 6):
        super().__init__()
        self.num_points = num_points
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(num_freqs).float() / 4)
        self.point_mlp = nn.Sequential(nn.Linear(3 + 6 * num_freqs, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.queries = nn.Parameter(torch.randn(1, num_tokens, hidden_dim) * 0.02)
        self.layers = nn.ModuleList([_TokenLayer(hidden_dim, num_heads) for _ in range(num_layers)])
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, token_dim))

    def forward(self, points: torch.Tensor):
        """(tokens, logvar zeros), each (B, K, token_dim): the signature of ShapeEncoder, read with a deterministic code.
        Clouds larger than num_points are subsampled, at random in training and with a fixed stride in eval."""
        B, N, _ = points.shape
        if N > self.num_points:
            if self.training:
                idx = torch.rand(B, N, device=points.device).argsort(dim=1)[:, :self.num_points]
            else:
                idx = torch.linspace(0, N - 1, self.num_points, device=points.device).long().expand(B, -1)
            points = points.gather(1, idx[..., None].expand(-1, -1, 3))
        angles = points[..., None] * self.freqs
        feat = self.point_mlp(torch.cat([points, angles.sin().flatten(2), angles.cos().flatten(2)], -1))
        q = self.queries.expand(B, -1, -1)
        for layer in self.layers:
            q = layer(q, feat)
        tokens = self.out(q)
        return tokens, torch.zeros_like(tokens)
