"""
Transformer Model for Sleep Stage Prediction
Input shape: (batch, lookback_window=512, num_features=4)
Output: (batch, 3) - Wake, NREM, REM
"""

import torch
import torch.nn as nn

from .base_model import BaseModel


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class TransformerBlock(nn.Module):
    """Single Transformer encoder block"""
    
    def __init__(self, embed_dim: int, n_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = RMSNorm(embed_dim)
        self.norm2 = RMSNorm(embed_dim)
        
        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm + attention
        normed = self.norm1(x)
        attn_out, _ = self.attention(normed, normed, normed, need_weights=False)
        x = x + attn_out
        
        # Pre-norm + feed-forward
        x = x + self.ff(self.norm2(x))
        return x


class TransformerModel(BaseModel):
    """
    Transformer for 3-class sleep stage classification
    
    Input: (batch, 512, 4)
    Output: (batch, 3)
    """

    def build(self) -> None:
        arch_cfg = self.config.architectures.transformer

        n_heads = arch_cfg.num_heads
        ff_dim = arch_cfg.ff_dim
        num_layers = arch_cfg.num_blocks
        dropout = arch_cfg.dropout

        seq_len = self.sequence_length  # 512
        n_features = self.num_features  # 4
        num_classes = 3  # Wake, NREM, REM

        # Fixed embedding dimension
        embed_dim = 128
        
        # Ensure divisible by n_heads
        if embed_dim % n_heads != 0:
            embed_dim = ((embed_dim // n_heads) + 1) * n_heads
        
        print(f"\n[Transformer Config]")
        print(f"   Input: ({seq_len}, {n_features})")
        print(f"   Embedding dim: {embed_dim}")
        print(f"   Num heads: {n_heads}")
        print(f"   FF dim: {ff_dim}")
        print(f"   Num layers: {num_layers}")
        print(f"   Output classes: {num_classes}")

        # Input projection
        self.projection = nn.Linear(n_features, embed_dim)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # Output normalization
        self.output_norm = RMSNorm(embed_dim)
        
        # Attention pooling
        self.attention_pool = nn.Linear(embed_dim, 1)
        
        # Classification head
        self.classifier = nn.Linear(embed_dim, num_classes)
        
        self.model = self._forward_impl

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, num_features)
        """
        # Project to embedding space
        x = self.projection(x)  # (batch, seq_len, embed_dim)
        
        # Transformer layers
        for layer in self.layers:
            x = layer(x)
        
        # Output normalization
        x = self.output_norm(x)  # (batch, seq_len, embed_dim)
        
        # Attention pooling
        attn_weights = torch.softmax(self.attention_pool(x), dim=1)
        x = (x * attn_weights).sum(dim=1)  # (batch, embed_dim)
        
        # Classify
        return self.classifier(x)  # (batch, 3)