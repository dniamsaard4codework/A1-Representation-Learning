"""A single pre-norm Transformer encoder block for the Vision Transformer.

LayerNorm -> Multi-head Self-Attention -> residual, then
LayerNorm -> MLP (GELU) -> residual. Kept in its own file (one class per file).
"""

import torch.nn as nn


class TransformerBlock(nn.Module):
    """One pre-norm Transformer encoder block."""

    def __init__(self, embed_dim, n_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x_ln = self.ln1(x)
        attn_out, _ = self.attn(x_ln, x_ln, x_ln)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x
