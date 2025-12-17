"""
Model Factory (PyTorch)
Creates model instances based on configuration
"""

from typing import Tuple
from torch.nn import Module

from .base_model import BaseModel
from .lstm_model import LSTMModel
from .transformer_model import TransformerModel
from .bidirectional_lstm_model import BidirectionalLSTMModel


MODEL_REGISTRY = {
    "lstm": LSTMModel,
    "transformer": TransformerModel,
    "bidirectional_lstm": BidirectionalLSTMModel,
}


def create_model(
    architecture: str,
    config,
    input_shape: Tuple[int, int],
    num_classes: int = 4,
) -> BaseModel:
    if architecture not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown architecture: {architecture}\n"
            f"Available architectures: {available}"
        )

    return MODEL_REGISTRY[architecture](config, input_shape, num_classes)


def list_available_models():
    return list(MODEL_REGISTRY.keys())


def get_model_info(architecture: str) -> str:
    info = {
        "lstm": "Multi-layer LSTM – classic recurrent baseline",
        "bidirectional_lstm": "BiLSTM – offline sequence modeling",
        "transformer": "Transformer encoder – self-attention based",
    }
    return info.get(architecture, "No information available")
