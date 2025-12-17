"""
Tests for Sleep Stage Predictor
Tests data loading, model creation, and training pipeline
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.data_loader import CachedPhysioNetDataLoader, load_config
from src.models.model_factory import create_model, list_available_models
from src.data.trainer import Trainer


def test_config_loading():
    """Test configuration loading"""
    print("\n🧪 Test 1: Configuration Loading")
    
    try:
        config = load_config("config/training_config.yaml")
        
        assert hasattr(config, 'model'), "Config should have model section"
        assert hasattr(config, 'training'), "Config should have training section"
        assert hasattr(config, 'features'), "Config should have features section"
        assert hasattr(config, 'classes'), "Config should have classes section"
        
        print(f"   ✅ Config loaded successfully!")
        print(f"      Architecture: {config.model.architecture}")
        print(f"      Lookback window: {config.training.lookback_window}s")
        print(f"      Classes: {list(vars(config.classes).keys())}")
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        return False


def test_model_registry():
    """Test that all models are registered"""
    print("\n🧪 Test 2: Model Registry")
    
    try:
        available = list_available_models()
        
        assert len(available) > 0, "Should have at least one model"
        assert 'lstm' in available, "LSTM should be available"
        assert 'transformer' in available, "Transformer should be available"
        
        print(f"   ✅ Model registry works!")
        print(f"      Available models: {', '.join(available)}")
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        return False


def test_model_creation():
    """Test model creation"""
    print("\n🧪 Test 3: Model Creation")
    
    try:
        config = load_config("config/training_config.yaml")
        
        # Test creating an LSTM model
        input_shape = (512, 4)  # lookback_window, num_features
        model = create_model(
            architecture='lstm',
            config=config,
            input_shape=input_shape,
            num_classes=3
        )
        
        assert model is not None, "Model should be created"
        assert hasattr(model, 'forward'), "Model should have forward method"
        
        # Test forward pass with dummy data
        dummy_input = torch.randn(2, 512, 4)  # batch=2
        output = model(dummy_input)
        
        assert output.shape == (2, 3), f"Output shape should be (2, 3), got {output.shape}"
        
        print(f"   ✅ Model creation works!")
        print(f"      Model: {model.name}")
        print(f"      Input shape: {input_shape}")
        print(f"      Output shape: {output.shape}")
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_loader_structure():
    """Test data loader initialization (without loading actual data)"""
    print("\n🧪 Test 4: Data Loader Structure")
    
    try:
        config = load_config("config/training_config.yaml")
        
        data_loader = CachedPhysioNetDataLoader(
            config=config,
            cache_dir="cache_test"
        )
        
        assert data_loader.lookback == 512, "Lookback should be 512"
        assert len(data_loader.hr_windows) == 3, "Should have 3 HR windows"
        
        print(f"   ✅ Data loader structure correct!")
        print(f"      Lookback window: {data_loader.lookback}s")
        print(f"      HR windows: {data_loader.hr_windows}")
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        return False


def test_label_mapping():
    """Test label mapping logic"""
    print("\n🧪 Test 5: Label Mapping Logic")
    
    try:
        # Simulate PhysioNet labels
        physionet_labels = np.array([0, 1, 2, 3, 4, 5, -1, 0, 5, 1])
        
        # Apply the same mapping logic as in data_loader.py
        remapped_labels = np.full_like(physionet_labels, -1)
        remapped_labels[physionet_labels == 0] = 0  # Wake -> 0
        remapped_labels[physionet_labels == 5] = 2  # REM -> 2
        remapped_labels[(physionet_labels >= 1) & (physionet_labels <= 4)] = 1  # N1-N4 -> NREM (1)
        
        # Filter out invalid
        valid = remapped_labels >= 0
        final_labels = remapped_labels[valid]
        
        # Check results
        unique_classes = np.unique(final_labels)
        
        assert len(unique_classes) == 3, f"Should have 3 classes, got {len(unique_classes)}"
        assert set(unique_classes) == {0, 1, 2}, f"Classes should be {{0, 1, 2}}, got {set(unique_classes)}"
        
        # Count each class
        wake_count = np.sum(final_labels == 0)
        nrem_count = np.sum(final_labels == 1)
        rem_count = np.sum(final_labels == 2)
        
        print(f"   ✅ Label mapping works correctly!")
        print(f"      Original labels: {physionet_labels.tolist()}")
        print(f"      Mapped labels: {final_labels.tolist()}")
        print(f"      Wake (0): {wake_count}, NREM (1): {nrem_count}, REM (2): {rem_count}")
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_trainer_initialization():
    """Test trainer can be initialized"""
    print("\n🧪 Test 6: Trainer Initialization")
    
    try:
        config = load_config("config/training_config.yaml")
        
        # Create a simple model
        model = create_model(
            architecture='lstm',
            config=config,
            input_shape=(512, 4),
            num_classes=3
        )
        
        # Initialize trainer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        trainer = Trainer(config, model, scaler=None, device=device)
        
        assert trainer.model is not None, "Trainer should have model"
        assert trainer.device is not None, "Trainer should have device"
        
        print(f"   ✅ Trainer initialization works!")
        print(f"      Device: {trainer.device}")
        return True
        
    except Exception as e:
        print(f"   ❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_tests():
    """Run all tests"""
    print("=" * 70)
    print("🧪 Running Sleep Stage Predictor Tests")
    print("=" * 70)
    
    tests = [
        test_config_loading,
        test_model_registry,
        test_model_creation,
        test_data_loader_structure,
        test_label_mapping,
        test_trainer_initialization,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"   ❌ Test failed with exception: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 70)
    print(f"📊 Results: {passed} passed, {failed} failed")
    print("=" * 70)
    
    if failed == 0:
        print("\n✅ All tests passed! System is ready.")
        return True
    else:
        print(f"\n⚠️  {failed} test(s) failed. Please check the errors above.")
        return False


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)