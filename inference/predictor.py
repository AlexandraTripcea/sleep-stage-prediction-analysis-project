"""
Backward-compatible Sleep Stage Predictor
Works with existing trained models without retraining
"""

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class SleepStagePredictor:
    """
    Inference wrapper for sleep stage prediction.
    BACKWARD COMPATIBLE - works with old checkpoints
    """

    STAGE_NAMES = ["wake", "nrem", "rem"]  # 3-class system

    def __init__(
        self,
        model_dir: str = "models",
        device: Optional[str] = None,
    ):
        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self.config = None
        self.lookback_window = None
        self.n_features = None

    # --------------------------------------------------
    # Model loading (BACKWARD COMPATIBLE)
    # --------------------------------------------------

    def _detect_architecture(self, state_dict: dict) -> str:
        """
        Auto-detect model architecture from state_dict keys.
        
        Returns:
            Architecture name (lstm, transformer, bidirectional_lstm, etc.)
        """
        keys = list(state_dict.keys())
        
        # Check for architecture-specific layer names
        if any('transformer' in k.lower() for k in keys):
            return 'transformer'
        elif any('lstm_blocks' in k and 'reverse' in k for k in keys):
            return 'bidirectional_lstm'
        elif any('lstm_blocks' in k for k in keys):
            return 'lstm'
        elif any('gru_blocks' in k for k in keys):
            return 'gru'
        elif any('conv_blocks' in k for k in keys):
            return 'cnn_lstm'
        elif 'projection.weight' in keys or 'layers.0.attention' in keys[0] if keys else False:
            return 'transformer'
        else:
            # Fallback: try to infer from layer names
            if any('attention' in k for k in keys):
                return 'transformer'
            elif 'lstm' in str(keys).lower():
                return 'lstm'
            else:
                raise ValueError(
                    f"Cannot auto-detect architecture from keys: {keys[:5]}...\n"
                    f"Please specify architecture explicitly in config."
                )

    def load_model(
        self,
        model_name: str,
        config_path: str = "config/training_config.yaml",
    ):
        """
        Load trained PyTorch model (backward compatible).
        
        AUTO-DETECTS architecture from checkpoint if config doesn't match!
        
        Works with OLD checkpoints (state_dict only) by:
        1. Loading checkpoint
        2. Auto-detecting actual architecture from layer names
        3. Recreating model structure
        4. Loading weights into recreated model

        Args:
            model_name: model filename without extension
            config_path: path to training config (needed for reconstruction)
        """
        from src.utils.config_loader import load_config
        from src.models.model_factory import create_model

        model_path = os.path.join(self.model_dir, f"{model_name}.pt")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        # Load training config to get parameters
        self.config = load_config(config_path)
        
        # Extract parameters from config
        self.lookback_window = self.config.training.lookback_window
        self.n_features = len(self.config.features.columns)
        
        input_shape = (self.lookback_window, self.n_features)
        num_classes = 3  # wake, nrem, rem

        print(f"\n📦 Loading model: {model_name}")

        # Load checkpoint
        checkpoint = torch.load(
            model_path, 
            map_location=self.device,
            weights_only=False  # Needed for older PyTorch
        )

        # Handle both OLD and NEW checkpoint formats
        if isinstance(checkpoint, dict):
            # Check if NEW format (has 'state_dict' key)
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                architecture = checkpoint.get('architecture', None)
                print("   ✅ New checkpoint format detected")
            # OLD format: the dict IS the state_dict
            else:
                state_dict = checkpoint
                architecture = None
                print("   ✅ Old checkpoint format detected")
        else:
            # Very old format: direct state_dict
            state_dict = checkpoint
            architecture = None
            print("   ✅ Legacy format detected")

        # Auto-detect architecture if not in checkpoint
        if architecture is None:
            architecture = self._detect_architecture(state_dict)
            print(f"   🔍 Auto-detected architecture: {architecture}")
        else:
            print(f"   📋 Architecture from checkpoint: {architecture}")

        # Verify against config (warn if mismatch)
        config_arch = self.config.model.architecture
        if config_arch != architecture:
            print(f"   ⚠️  Config says '{config_arch}' but checkpoint is '{architecture}'")
            print(f"   ✅ Using detected architecture: {architecture}")

        print(f"   Input shape: {input_shape}")
        print(f"   Device: {self.device}")

        # Recreate model architecture
        print(f"   🏗️  Recreating {architecture} model...")
        self.model = create_model(
            architecture=architecture,
            config=self.config,
            input_shape=input_shape,
            num_classes=num_classes
        )

        # Load weights into recreated model
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        print(f"   ✅ Model loaded and ready for inference\n")

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------

    def predict(
        self,
        hr: np.ndarray,
        mx: np.ndarray,
        my: np.ndarray,
        mz: np.ndarray,
        steps: float | int = 0,
    ) -> Tuple[str, float]:
        """
        Predict sleep stage for a single window.
        
        NOTE: Feature construction must match training exactly!
        Current training uses: [motion_magnitude, hr_std_30, hr_std_60, hr_std_120]
        """
        self._validate_ready()
        
        # Get expected window size from config
        expected_len = self.lookback_window
        
        # Validate input lengths
        for name, arr in {"hr": hr, "mx": mx, "my": my, "mz": mz}.items():
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{name} must be numpy array")
            if len(arr) != expected_len:
                raise ValueError(
                    f"{name} length mismatch: expected {expected_len}, got {len(arr)}"
                )

        # ====== CRITICAL: MATCH TRAINING FEATURES ======
        # Training uses: [motion_magnitude, hr_std_30, hr_std_60, hr_std_120]
        
        # 1. Motion magnitude
        motion_mag = np.sqrt(mx**2 + my**2 + mz**2)
        motion_mag = np.maximum(motion_mag - 1.0, 0)  # Remove gravity
        
        # 2. HR rolling std features (match training exactly)
        def rolling_std(x: np.ndarray, window: int) -> np.ndarray:
            """Rolling std matching training implementation"""
            out = np.zeros_like(x, dtype=np.float32)
            for i in range(len(x)):
                start = max(0, i - window + 1)
                w = x[start:i + 1]
                out[i] = np.std(w) if len(w) > 1 else 0.0
            return out
        
        hr_std_30 = rolling_std(hr, 30)
        hr_std_60 = rolling_std(hr, 60)
        hr_std_120 = rolling_std(hr, 120)
        
        # Construct features in exact training order
        features = np.stack([
            motion_mag,
            hr_std_30,
            hr_std_60,
            hr_std_120,
        ], axis=-1)  # Shape: (lookback_window, 4)
        
        # Sanity check
        if features.shape != (expected_len, self.n_features):
            raise ValueError(
                f"Feature shape mismatch: got {features.shape}, "
                f"expected ({expected_len}, {self.n_features})"
            )

        # Convert to tensor and add batch dimension
        x = torch.tensor(features, dtype=torch.float32)
        x = x.unsqueeze(0).to(self.device)  # (1, lookback_window, n_features)

        # Inference
        with torch.no_grad():
            logits = self.model(x)  # (1, 3)
            probs = F.softmax(logits, dim=-1)

        probs = probs.squeeze(0).cpu().numpy()  # (3,)

        # Get prediction
        idx = int(np.argmax(probs))
        stage = self.STAGE_NAMES[idx]
        confidence = float(probs[idx])

        return stage, confidence

    # --------------------------------------------------
    # Validation helpers
    # --------------------------------------------------

    def _validate_ready(self):
        if self.model is None:
            raise RuntimeError(
                "Model not loaded. Call load_model() first."
            )
        if self.lookback_window is None:
            raise RuntimeError(
                "Model config not loaded properly."
            )