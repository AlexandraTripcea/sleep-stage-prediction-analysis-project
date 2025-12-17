"""
Simple LSTM Model (PyTorch)
Matches the architecture pattern of other models
"""

import torch
import torch.nn as nn

from .base_model import BaseModel


class LSTMModel(BaseModel):
    """
    Simple single-direction LSTM for sleep stage classification
    
    Architecture:
    - Stacked LSTM layers (configurable)
    - Dropout for regularization
    - Single linear classifier
    
    Input shape: (batch, lookback_window, num_features)
    Output: (batch, 3) - Wake, NREM, REM
    """

    def build(self) -> None:
        arch_cfg = self.config.architectures.lstm

        lstm_layers = arch_cfg.layers          # e.g. [64]
        dropout = arch_cfg.dropout             # e.g. 0.3

        print(f"\n[LSTM Config - Simple]")
        print(f"   Input: ({self.sequence_length}, {self.num_features})")
        print(f"   LSTM layers: {lstm_layers}")
        print(f"   Dropout: {dropout}")
        print(f"   Output classes: {self.num_classes}")

        # Simple LSTM stack
        self.lstm_blocks = nn.ModuleList()

        input_size = self.num_features
        for hidden_size in lstm_layers:
            self.lstm_blocks.append(
                nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    batch_first=True,
                    bidirectional=False,  # Single-direction
                )
            )
            input_size = hidden_size

        self.dropout = nn.Dropout(dropout)

        # Classification head (single linear layer)
        final_dim = lstm_layers[-1]
        self.fc = nn.Linear(final_dim, self.num_classes)

        # Bind forward
        self.model = self._forward_impl

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simple forward pass
        x: (batch, seq_len, num_features)
        """
        # LSTM processing
        for lstm in self.lstm_blocks:
            x, _ = lstm(x)
            x = self.dropout(x)

        # Use last timestep
        x = x[:, -1, :]  # (batch, hidden)

        # Direct classification
        return self.fc(x)