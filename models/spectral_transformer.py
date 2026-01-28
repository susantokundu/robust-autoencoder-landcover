# -*- coding: utf-8 -*-
"""
Created on Sat Apr 26 16:22:30 2025

@author: Ami
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout):
        super(TransformerLayer, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        # Self-attention
        attn_output, attn_weights = self.attn(x, x, x, need_weights=True)
        x = self.norm1(x + self.dropout(attn_output))
        # Feed-forward
        ff_output = self.ff(x)
        x = self.norm2(x + self.dropout(ff_output))

        if return_attn:
            return x, attn_weights  # (B, T, E), (B, num_heads, T, T)
        else:
            return x, None

class SpectralTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, num_layers, ff_dim, dropout):
        super(SpectralTransformer, self).__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)

        self.transformer_layers = nn.ModuleList([
            TransformerLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        self.classifier = nn.Linear(embed_dim, 4)  # num_classes = 4 (change if needed)

    def forward(self, x, return_attn=False):
        # x shape: (B, N, input_dim), where N is patch flattened spatial dimension (e.g., 3x3 = 9)
        x = self.embedding(x)  # (B, N, embed_dim)

        attn_weights = None
        for layer in self.transformer_layers:
            x, attn = layer(x, return_attn=return_attn)
            if return_attn:
                attn_weights = attn  # keep only the last layer's attention weights

        out = self.classifier(x)  # (B, N, num_classes)

        if return_attn:
            return out, attn_weights
        else:
            return out
