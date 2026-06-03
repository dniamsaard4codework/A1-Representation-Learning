"""Patch embedding for the Vision Transformer.

Cuts the image into non-overlapping patches and linearly embeds each one. A single
Conv2d with ``kernel_size == stride == patch_size`` tiles the image into patches
and projects each to ``embed_dim`` in one operation. Kept in its own file (one
class per file).
"""

import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Split an image into patches and project each to ``embed_dim``."""

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)          # (N, embed_dim, H/P, W/P)
        x = x.flatten(2)          # (N, embed_dim, n_patches)
        return x.transpose(1, 2)  # (N, n_patches, embed_dim)
