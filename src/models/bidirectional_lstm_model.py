"""
Bidirectional LSTM Model (PyTorch)
Processes sequences in both forward and backward directions
Optimized for low memory usage and fast training
"""

import torch
import torch.nn as nn

from .base_model import BaseModel


class BidirectionalLSTMModel(BaseModel):
    """
    Lightweight Bidirectional LSTM model for sleep stage classification
    
    Architecture:
    - Single BiLSTM layer (configurable size)
    - Dropout for regularization
    - Single linear classifier
    
    Input shape: (batch, lookback_window, num_features)
    Output: (batch, 3) - Wake, NREM, REM
    
    Parameters are drastically reduced for faster training:
    - Single LSTM layer instead of stacked layers
    - No batch/layer normalization overhead
    - Direct classification without deep head
    - Smaller hidden dimensions
    """

    def build(self) -> None:
        arch_cfg = self.config.architectures.bidirectional_lstm

        lstm_layers = arch_cfg.layers          # e.g. [64]
        dropout = arch_cfg.dropout             # e.g. 0.3
        dense_units = arch_cfg.dense_units     # e.g. 32
        dense_dropout = getattr(arch_cfg, 'dense_dropout', 0.2)

        print(f"\n[Bidirectional LSTM Config - LIGHTWEIGHT]")
        print(f"   Input: ({self.sequence_length}, {self.num_features})")
        print(f"   LSTM layers: {lstm_layers}")
        print(f"   Dropout: {dropout}")
        print(f"   Dense units: {dense_units}")
        print(f"   Output classes: {self.num_classes}")

        # Simple LSTM stack (no complex normalization)
        self.lstm_blocks = nn.ModuleList()

        input_size = self.num_features
        
        for hidden_size in lstm_layers:
            self.lstm_blocks.append(
                nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    batch_first=True,
                    bidirectional=True,
                )
            )
            input_size = hidden_size * 2  # Bidirectional doubles the output

        self.dropout = nn.Dropout(dropout)

        # Simple classification head (single layer)
        final_size = lstm_layers[-1] * 2  # Last layer is bidirectional
        self.fc = nn.Linear(final_size, self.num_classes)

        # Bind forward
        self.model = self._forward_impl

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """
        Lightweight forward pass
        x: (batch, seq_len, num_features)
        """
        # Simple LSTM processing
        for lstm in self.lstm_blocks:
            x, _ = lstm(x)
            x = self.dropout(x)

        # Use last timestep (captures both forward and backward context)
        x = x[:, -1, :]   # (batch, hidden*2)

        # Direct classification
        return self.fc(x)