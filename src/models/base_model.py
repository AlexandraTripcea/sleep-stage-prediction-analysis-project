"""
Base Model Interface (PyTorch)
Abstract class that all model architectures must implement
"""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all sleep stage prediction models
    """

    def __init__(
        self,
        config: Any,
        input_shape: Tuple[int, int],
        num_classes: int = 4,
    ):
        """
        Args:
            config: Configuration object with model parameters
            input_shape: (sequence_length, num_features)
            num_classes: Number of output classes
        """
        super().__init__()

        self.config = config
        self.sequence_length, self.num_features = input_shape
        self.num_classes = num_classes

        self.model: nn.Module | None = None
        self.criterion: nn.Module | None = None
        self.optimizer: optim.Optimizer | None = None

        # build immediately (recommended in PyTorch)
        self.build()
        self._init_training_components()

    # ------------------------- Architecture ------------------------- #

    @abstractmethod
    def build(self) -> None:
        """
        Build model layers.
        Must set self.model (or define layers directly on self).
        """
        raise NotImplementedError

    # ------------------------- Training setup ------------------------- #

    def _init_training_components(self) -> None:
        """
        Initialize loss and optimizer.
        Can be overridden by subclasses.
        """
        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = optim.Adam(
            self.parameters(),
            lr=getattr(self.config, "learning_rate", 1e-3),
            weight_decay=getattr(self.config, "weight_decay", 0.0),
        )

    # ------------------------- Forward ------------------------- #

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Subclasses usually just call self.model(x).
        """
        if self.model is None:
            raise RuntimeError("Model not built.")
        return self.model(x)

    # ------------------------- Utilities ------------------------- #

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def summary(self) -> None:
        """
        Print model architecture (PyTorch-style).
        """
        print(f"\nModel: {self.name}")
        print(self)
        print("-" * 60)
