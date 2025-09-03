"""
Model I/O and artifact management utilities.

This module provides functions to save, load, and manage model artifacts
in a standardized way across the project.
"""
import json
import os
import joblib
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Union

# Optional imports
try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from ..config.settings import (
    UNSUPERVISED_MODELS_DIR as UNSUPERVISED_MODEL_DIR,
    SUPERVISED_MODELS_DIR as SUPERVISED_MODEL_DIR,
    PREPROCESSING_DIR,
    MODEL_METADATA_FILE,
    MODEL_VERSION
)

# Type aliases
ModelType = Union[
    'sklearn.base.BaseEstimator',
    'tensorflow.keras.Model',
    'torch.nn.Module',
    object  # For other serializable objects
]

def _ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if it doesn't."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def save_sklearn_model(
    model: 'sklearn.base.BaseEstimator',
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Save a scikit-learn model with metadata."""
    filepath = Path(filepath).with_suffix('.pkl')
    _ensure_dir(filepath.parent)
    
    # Add model metadata
    if metadata is None:
        metadata = {}
    
    metadata.update({
        'model_type': 'sklearn',
        'model_class': model.__class__.__name__,
        'model_module': model.__class__.__module__,
        'model_version': getattr(model, '__version__', 'unknown'),
        'saved_at': str(np.datetime64('now'))
    })
    
    # Save model
    joblib.dump(model, filepath)
    
    # Save metadata
    meta_file = filepath.with_suffix('.json')
    with open(meta_file, 'w') as f:
        json.dump(metadata, f, indent=2)

def save_tensorflow_model(
    model: 'tensorflow.keras.Model',
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Save a TensorFlow/Keras model with metadata."""
    filepath = Path(filepath).with_suffix('')  # TensorFlow adds its own suffix
    _ensure_dir(filepath.parent)
    
    # Add model metadata
    if metadata is None:
        metadata = {}
    
    metadata.update({
        'model_type': 'tensorflow',
        'model_class': model.__class__.__name__,
        'model_config': model.get_config(),
        'saved_at': str(np.datetime64('now'))
    })
    
    # Save model and metadata
    model.save(filepath)
    meta_file = filepath.parent / f"{filepath.name}_meta.json"
    with open(meta_file, 'w') as f:
        json.dump(metadata, f, indent=2)

def save_pytorch_model(
    model: 'torch.nn.Module',
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs
) -> None:
    """Save a PyTorch model with metadata."""
    filepath = Path(filepath).with_suffix('.pt')
    _ensure_dir(filepath.parent)
    
    # Add model metadata
    if metadata is None:
        metadata = {}
    
    metadata.update({
        'model_type': 'pytorch',
        'model_class': model.__class__.__name__,
        'model_state_dict': True,
        'saved_at': str(np.datetime64('now')),
        **kwargs
    })
    
    # Save model state dict and metadata
    torch.save({
        'model_state_dict': model.state_dict(),
        'metadata': metadata
    }, filepath)

def save_preprocessor(
    preprocessor: object,
    name: str,
    metadata: Optional[Dict[str, Any]] = None
) -> Path:
    """Save a preprocessing object with metadata."""
    output_dir = _ensure_dir(PREPROCESSING_DIR)
    filepath = output_dir / f"{name}.pkl"
    
    if metadata is None:
        metadata = {}
    
    metadata.update({
        'preprocessor_type': preprocessor.__class__.__name__,
        'saved_at': str(np.datetime64('now')),
        'version': MODEL_VERSION
    })
    
    joblib.dump(preprocessor, filepath)
    
    # Save metadata
    meta_file = output_dir / f"{name}_meta.json"
    with open(meta_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Update global preprocessing metadata
    update_preprocessing_metadata(name, metadata)
    
    return filepath

def save_unsupervised_model(
    model: ModelType,
    model_type: str,
    metadata: Optional[Dict[str, Any]] = None
) -> Path:
    """Save an unsupervised model with metadata."""
    output_dir = _ensure_dir(UNSUPERVISED_MODEL_DIR)
    timestamp = str(np.datetime64('now')).replace(':', '-')
    filename = f"{model_type}_{timestamp}"
    filepath = output_dir / filename
    
    # Save based on model type
    if hasattr(model, 'save'):  # Keras model
        save_tensorflow_model(model, filepath, metadata)
    elif hasattr(model, 'state_dict'):  # PyTorch model
        save_pytorch_model(model, filepath, metadata)
    else:  # scikit-learn model
        save_sklearn_model(model, filepath, metadata)
    
    # Update global unsupervised metadata
    update_unsupervised_metadata(model_type, metadata or {}, filename)
    
    return filepath

def save_supervised_model(
    model: ModelType,
    model_type: str,
    metrics: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    is_best: bool = False
) -> Path:
    """Save a supervised model with metrics and metadata."""
    output_dir = _ensure_dir(SUPERVISED_MODEL_DIR)
    timestamp = str(np.datetime64('now')).replace(':', '-')
    filename = f"{model_type}_{timestamp}"
    filepath = output_dir / filename
    
    # Add metrics to metadata
    if metadata is None:
        metadata = {}
    
    metadata.update({
        'metrics': metrics,
        'is_best': is_best
    })
    
    # Save based on model type
    if hasattr(model, 'save'):  # Keras model
        save_tensorflow_model(model, filepath, metadata)
    elif hasattr(model, 'state_dict'):  # PyTorch model
        save_pytorch_model(model, filepath, metadata)
    else:  # scikit-learn model
        save_sklearn_model(model, filepath, metadata)
    
    # If this is the best model, create a symlink
    if is_best:
        best_path = output_dir / "best_model"
        if best_path.exists():
            best_path.unlink()
        best_path.symlink_to(filepath.name)
    
    # Update global supervised metadata
    update_supervised_metadata(model_type, metadata, filename, is_best)
    
    return filepath

def update_unsupervised_metadata(
    model_type: str,
    metadata: Dict[str, Any],
    filename: str
) -> None:
    """Update the global unsupervised metadata file."""
    meta_file = _ensure_dir(UNSUPERVISED_MODEL_DIR) / "unsupervised_meta.json"
    
    if meta_file.exists():
        with open(meta_file, 'r') as f:
            data = json.load(f)
    else:
        data = {}
    
    if model_type not in data:
        data[model_type] = []
    
    # Add new entry
    entry = {
        'filename': str(filename),
        'timestamp': str(np.datetime64('now')),
        'metadata': metadata
    }
    data[model_type].append(entry)
    
    # Keep only the last 10 entries per model type
    data[model_type] = data[model_type][-10:]
    
    # Save updated metadata
    with open(meta_file, 'w') as f:
        json.dump(data, f, indent=2)

def update_supervised_metadata(
    model_type: str,
    metadata: Dict[str, Any],
    filename: str,
    is_best: bool = False
) -> None:
    """Update the global supervised metadata file."""
    meta_file = _ensure_dir(SUPERVISED_MODEL_DIR) / "supervised_meta.json"
    
    if meta_file.exists():
        with open(meta_file, 'r') as f:
            data = json.load(f)
    else:
        data = {
            'best_models': {},
            'model_history': {}
        }
    
    # Update model history
    if model_type not in data['model_history']:
        data['model_history'][model_type] = []
    
    entry = {
        'filename': str(filename),
        'timestamp': str(np.datetime64('now')),
        'metrics': metadata.get('metrics', {}),
        'is_best': is_best
    }
    
    data['model_history'][model_type].append(entry)
    
    # Update best model if needed
    if is_best:
        data['best_models'][model_type] = {
            'filename': str(filename),
            'metrics': metadata.get('metrics', {})
        }
    
    # Keep only the last 10 entries per model type
    data['model_history'][model_type] = data['model_history'][model_type][-10:]
    
    # Save updated metadata
    with open(meta_file, 'w') as f:
        json.dump(data, f, indent=2)

def update_preprocessing_metadata(
    preprocessor_name: str,
    metadata: Dict[str, Any]
) -> None:
    """Update the global preprocessing metadata file."""
    meta_file = _ensure_dir(PREPROCESSING_DIR) / "preprocessing_meta.json"
    
    if meta_file.exists():
        with open(meta_file, 'r') as f:
            data = json.load(f)
    else:
        data = {}
    
    # Update or add preprocessor metadata
    data[preprocessor_name] = {
        'timestamp': str(np.datetime64('now')),
        'metadata': metadata
    }
    
    # Save updated metadata
    with open(meta_file, 'w') as f:
        json.dump(data, f, indent=2)

def load_model(filepath: Union[str, Path]) -> ModelType:
    """Load a saved model with automatic type detection."""
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    # Check for metadata file
    meta_file = filepath.with_suffix('.json')
    if not meta_file.exists():
        meta_file = filepath.parent / f"{filepath.stem}_meta.json"
    
    if meta_file.exists():
        with open(meta_file, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
    
    # Load model based on type
    model_type = metadata.get('model_type', 'sklearn')
    
    if model_type == 'tensorflow':
        return tf.keras.models.load_model(filepath)
    elif model_type == 'pytorch':
        checkpoint = torch.load(filepath)
        # Note: You'll need to initialize the model first, then load state_dict
        return checkpoint
    else:  # Assume scikit-learn
        return joblib.load(filepath)

# Example usage:
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Example: Save a scikit-learn model
    X, y = make_classification(n_samples=100, n_features=20, random_state=42)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    # Save with metadata
    save_supervised_model(
        model=model,
        model_type="random_forest",
        metrics={"accuracy": 0.95, "f1": 0.94},
        metadata={"n_estimators": 10, "max_depth": None},
        is_best=True
    )
