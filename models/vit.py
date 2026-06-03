"""A small Vision Transformer (Dosovitskiy et al., 2020) trained from scratch.

ViT throws away convolutions entirely: it cuts the image into fixed-size patches
(``PatchEmbedding``), treats each patch as a token, prepends a learnable ``[CLS]``
token, adds positional embeddings, and runs the sequence through a stack of
``TransformerBlock``s. The ``[CLS]`` output is used for classification. The two
sub-modules live in their own files (one class per file).

This is the lab's compact configuration tuned for CIFAR-10 (32x32 images, 4x4
patches -> 64 tokens, embed_dim 128, depth 6, 4 heads). It has *no* inductive
bias for locality/translation, which is exactly why it underperforms CNNs on a
small dataset like CIFAR-10 when trained from scratch.
"""

import torch
import torch.nn as nn

from .patch_embedding import PatchEmbedding
from .transformer_block import TransformerBlock


class ViTSmall(nn.Module):
    """A small ViT for CIFAR-10 (32x32 images), built from scratch."""

    def __init__(self, img_size=32, patch_size=4, in_channels=3,
                 embed_dim=128, depth=6, n_heads=4, num_classes=10, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        n_patches = (img_size // patch_size) ** 2

        # Learnable classification token + positional embeddings (one per token,
        # including the CLS token at index 0).
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, n_heads, dropout=dropout) for _ in range(depth)
        ])
        self.ln = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x):
        n = x.shape[0]
        x = self.patch_embed(x)
        cls = self.cls_token.expand(n, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.dropout(x + self.pos_embed)
        x = self.blocks(x)
        x = self.ln(x[:, 0])  # take the CLS token's final representation
        return self.head(x)
