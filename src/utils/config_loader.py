"""
Configuration Loader
Loads and validates training configuration from YAML
"""

import yaml
from pathlib import Path
from typing import Dict, Any


class Config:
    """Configuration container with dot notation access"""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict
        
        # Create nested Config objects for nested dicts
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def __getitem__(self, key):
        return self._config[key]
    
    def __repr__(self):
        return f"Config({self._config})"
    
    def to_dict(self):
        return self._config


def load_config(config_path: str = "config/training_config.yaml") -> Config:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Config object with dot notation access
    """
    config_file = Path(config_path)

    print(f"Loading configuration from: {config_file.resolve()}")
    
    if not config_file.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Please ensure config/training_config.yaml exists"
        )
    
    with open(config_file, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def save_config(config: Config, output_path: str):
    """Save configuration to YAML file"""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False)


def print_config(config: Config, indent: int = 0):
    """Pretty print configuration"""
    for key, value in config._config.items():
        if isinstance(value, dict):
            print("  " * indent + f"{key}:")
            print_config(Config(value), indent + 1)
        else:
            print("  " * indent + f"{key}: {value}")


if __name__ == '__main__':
    # Test config loading
    config = load_config()
    print("Configuration loaded successfully!")
    print("\n" + "="*60)
    print_config(config)
