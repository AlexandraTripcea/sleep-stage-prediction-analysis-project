"""
Training Script with Cached Data Loading
Significantly faster for repeated training runs
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.data_loader import CachedPhysioNetDataLoader, load_config, clear_all_cache
from src.data.trainer import Trainer
from src.models.model_factory import create_model
import torch


def main():
    parser = argparse.ArgumentParser(description='Train Sleep Stage Predictor with Caching')
    parser.add_argument('--config', default='config/training_config.yaml',
                        help='Path to config file')
    parser.add_argument('--no-cache', action='store_true',
                        help='Disable cache and reprocess all subjects')
    parser.add_argument('--clear-cache', action='store_true',
                        help='Clear cache before training')
    parser.add_argument('--cache-dir', default='cache',
                        help='Cache directory path')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Sleep Stage Predictor - LIGHTWEIGHT TRAINING")
    print("=" * 70)
    
    # Clear cache if requested
    if args.clear_cache:
        print("\nClearing cache...")
        clear_all_cache(args.cache_dir)
        print()
    
    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print(f"Please ensure {args.config} exists")
        return 1
    
    print("\nConfiguration:")
    print("-" * 70)
    print(f"Config file: {args.config}")
    print(f"Model: {config.model.architecture.upper()}")
    print(f"Approach: 3-class system (Wake, NREM, REM)")
    print(f"Lookback window: {config.training.lookback_window}s")
    print(f"Batch size: {config.training.batch_size}")
    print(f"Epochs: {config.training.epochs}")
    print(f"Features: {config.features.columns}")
    print(f"Caching: {'Disabled' if args.no_cache else 'Enabled'}")
    print(f"Cache dir: {args.cache_dir}")
    print("-" * 70)
    
    # Initialize cached data loader
    print("\n" + "=" * 70)
    print("Loading Data (With Caching)")
    print("=" * 70)
    
    data_loader = CachedPhysioNetDataLoader(config, cache_dir=args.cache_dir)
    
    try:
        # Load and prepare data with caching
        use_cache = not args.no_cache
        X_train, X_test, y_train, y_test, scaler = data_loader.prepare_data(use_cache=use_cache)
        
        print(f"\nData loaded successfully!")
        print(f"   Training samples: {X_train.shape[0]}")
        print(f"   Test samples: {X_test.shape[0]}")
        print(f"   Input shape: {X_train.shape[1:]} (lookback_window, features)")
        
    except Exception as e:
        print(f"\nError loading data: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Create model
    print("\n" + "=" * 70)
    print("Building Model")
    print("=" * 70)
    
    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Input shape: (lookback_window, num_features)
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    print(f"\nCreating {config.model.architecture.upper()} model...")
    print(f"Input shape: {input_shape}")
    
    try:
        model = create_model(
            architecture=config.model.architecture,
            config=config,
            input_shape=input_shape,
            num_classes=3  # Wake, NREM, REM
        )
        
        print(f"\nModel created: {model.name}")
        print("\nModel Architecture:")
        model.summary()
        
    except Exception as e:
        print(f"\nError creating model: {e}")
        print(f"\nMake sure your config has the right architecture section!")
        print(f"Architecture: {config.model.architecture}")
        print(f"Available architectures: lstm, bidirectional_lstm, gru, transformer")
        import traceback
        traceback.print_exc()
        return 1
    
    # Train model
    print("\n" + "=" * 70)
    print("Training (3-Class System)")
    print("=" * 70)
    
    trainer = Trainer(config, model, scaler, device=device)
    
    try:
        trainer.train(X_train, y_train, X_test, y_test)
        
        # Evaluate
        print("\n" + "=" * 70)
        print("Final Evaluation")
        print("=" * 70)
        
        trainer.evaluate(X_test, y_test)
        
        # Save
        model_name = f"lightweight_{config.model.architecture}_sleep_model"
        trainer.save_model(model_name)
        
        print("\n" + "=" * 70)
        print("Training Completed Successfully!")
        print("=" * 70)
        print(f"\nModel saved as: {model_name}")
        print(f"Location: {config.model.save_dir}/")
        
        if use_cache:
            print(f"\nTips:")
            print(f"   - Cache will be reused in future runs (much faster!)")
            print(f"   - Use --no-cache to reprocess all subjects")
            print(f"   - Use --clear-cache to start fresh")
        
        print(f"\nNext steps:")
        print(f"   1. Try different model architectures in config")
        print(f"   2. Experiment with hyperparameters")
        print(f"   3. Run: streamlit run app.py")
        
        return 0
        
    except KeyboardInterrupt:
        print(f"\n\nTraining interrupted by user")
        print("Partial progress may have been saved")
        return 1
        
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)