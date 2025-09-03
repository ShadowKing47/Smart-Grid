"""
Model persistence utilities for saving and loading different types of models.

This module provides functions to save and load models in a consistent way,
handling different model types (scikit-learn, TensorFlow, PyTorch) and their
associated metadata.
"""
import json
import joblib
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Union, Tuple
import warnings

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
    UNSUPERVISED_MODELS_DIR,
    SUPERVISED_MODELS_DIR,
    PREPROCESSING_DIR,
    MODEL_VERSION,
    RANDOM_STATE
)

def save_model(
    model: Any,
    model_name: str,
    model_type: str = 'supervised',
    metadata: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
    **kwargs
) -> Tuple[Path, Dict[str, Any]]:
    """Save a model with metadata.
    
    Args:
        model: The model to save
        model_name: Name for the model (will be used in filename)
        model_type: Type of model ('supervised', 'unsupervised', or 'preprocessing')
        metadata: Additional metadata to store with the model
        is_best: Whether this is the best model of its type
        **kwargs: Additional arguments for model-specific saving
        
    Returns:
        Tuple of (model_path, metadata)
    """
    if metadata is None:
        metadata = {}
    
    # Add common metadata
    metadata.update({
        'model_type': _get_model_type(model),
        'model_name': model_name,
        'model_version': MODEL_VERSION,
        'saved_at': str(np.datetime64('now')),
        'random_state': RANDOM_STATE,
        **metadata
    })
    
    # Determine save directory
    if model_type == 'unsupervised':
        save_dir = UNSUPERVISED_MODELS_DIR
    elif model_type == 'supervised':
        save_dir = SUPERVISED_MODELS_DIR
    elif model_type == 'preprocessing':
        save_dir = PREPROCESSING_DIR
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Ensure directory exists
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = np.datetime64('now').astype(str).replace(':', '-')
    filename = f"{model_name}_{timestamp}"
    
    # Save the model based on its type
    model_path, metadata = _save_model_by_type(
        model=model,
        save_dir=save_dir,
        filename=filename,
        metadata=metadata,
        **kwargs
    )
    
    # If this is the best model, create a symlink
    if is_best:
        best_path = save_dir / f"best_{model_name}"
        if best_path.exists():
            best_path.unlink()
        best_path.symlink_to(model_path.name)
    
    return model_path, metadata

def _get_model_type(model: Any) -> str:
    """Determine the type of the model."""
    model_class = model.__class__.__module__ + '.' + model.__class__.__name__
    
    if 'sklearn' in model_class:
        return 'sklearn'
    elif 'tensorflow' in model_class or 'keras' in model_class:
        return 'tensorflow'
    elif 'torch' in model_class:
        return 'pytorch'
    else:
        return 'unknown'

def _save_model_by_type(
    model: Any,
    save_dir: Path,
    filename: str,
    metadata: Dict[str, Any],
    **kwargs
) -> Tuple[Path, Dict[str, Any]]:
    """Save a model based on its type."""
    model_type = _get_model_type(model)
    
    if model_type == 'tensorflow' and TENSORFLOW_AVAILABLE:
        return _save_tensorflow_model(model, save_dir, filename, metadata, **kwargs)
    elif model_type == 'pytorch' and TORCH_AVAILABLE:
        return _save_pytorch_model(model, save_dir, filename, metadata, **kwargs)
    else:  # Default: use joblib for scikit-learn and other Python objects
        return _save_sklearn_model(model, save_dir, filename, metadata, **kwargs)

def _save_sklearn_model(
    model: Any,
    save_dir: Path,
    filename: str,
    metadata: Dict[str, Any],
    **kwargs
) -> Tuple[Path, Dict[str, Any]]:
    """Save a scikit-learn model with joblib."""
    model_path = save_dir / f"{filename}.pkl"
    
    # Add sklearn-specific metadata
    if hasattr(model, 'get_params'):
        metadata['parameters'] = model.get_params()
    if hasattr(model, 'classes_'):
        metadata['classes'] = model.classes_.tolist()
    if hasattr(model, 'n_features_in_'):
        metadata['n_features_in'] = model.n_features_in_
    if hasattr(model, 'feature_names_in_'):
        metadata['feature_names_in'] = model.feature_names_in_.tolist()
    
    # Save the model
    joblib.dump(model, model_path, **kwargs)
    
    # Save metadata
    meta_path = save_dir / f"{filename}_meta.json"
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return model_path, metadata

def _save_tensorflow_model(
    model: Any,
    save_dir: Path,
    filename: str,
    metadata: Dict[str, Any],
    **kwargs
) -> Tuple[Path, Dict[str, Any]]:
    """Save a TensorFlow/Keras model."""
    if not TENSORFLOW_AVAILABLE:
        warnings.warn("TensorFlow not available, falling back to joblib")
        return _save_sklearn_model(model, save_dir, filename, metadata, **kwargs)
    
    model_path = save_dir / filename
    
    # Add TensorFlow-specific metadata
    if hasattr(model, 'get_config'):
        metadata['model_config'] = model.get_config()
    if hasattr(model, 'input_shape'):
        metadata['input_shape'] = model.input_shape
    if hasattr(model, 'output_shape'):
        metadata['output_shape'] = model.output_shape
    
    # Save the model
    model.save(str(model_path), **kwargs)
    
    # Save metadata
    meta_path = save_dir / f"{filename}_meta.json"
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return model_path, metadata

def _save_pytorch_model(
    model: Any,
    save_dir: Path,
    filename: str,
    metadata: Dict[str, Any],
    **kwargs
) -> Tuple[Path, Dict[str, Any]]:
    """Save a PyTorch model."""
    if not TORCH_AVAILABLE:
        warnings.warn("PyTorch not available, falling back to joblib")
        return _save_sklearn_model(model, save_dir, filename, metadata, **kwargs)
    
    model_path = save_dir / f"{filename}.pt"
    
    # Add PyTorch-specific metadata
    metadata['model_class'] = model.__class__.__name__
    
    # Save the model state dict
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_class': model.__class__.__name__,
        'metadata': metadata
    }, str(model_path), **kwargs)
    
    # Save metadata separately for easier inspection
    meta_path = save_dir / f"{filename}_meta.json"
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return model_path, metadata

def load_model(
    model_path: Union[str, Path],
    model_class: Optional[Any] = None,
    **kwargs
) -> Tuple[Any, Dict[str, Any]]:
    """Load a saved model with its metadata.
    
    Args:
        model_path: Path to the saved model
        model_class: Optional model class for PyTorch models
        **kwargs: Additional arguments for model loading
        
    Returns:
        Tuple of (model, metadata)
    """
    model_path = Path(model_path)
    
    # Check for metadata file
    meta_path = model_path.with_suffix('.json')
    if not meta_path.exists():
        meta_path = model_path.parent / f"{model_path.stem}_meta.json"
    
    # Load metadata
    if meta_path.exists():
        with open(meta_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {}
    
    # Determine model type from metadata or file extension
    model_type = metadata.get('model_type')
    if model_type is None:
        if model_path.suffix in ['.h5', '.hdf5', '.tf']:
            model_type = 'tensorflow'
        elif model_path.suffix in ['.pt', '.pth']:
            model_type = 'pytorch'
        else:
            model_type = 'sklearn'
    
    # Load the model based on its type
    if model_type == 'tensorflow' and TENSORFLOW_AVAILABLE:
        model = tf.keras.models.load_model(str(model_path), **kwargs)
    elif model_type == 'pytorch' and TORCH_AVAILABLE:
        if model_class is None:
            raise ValueError("model_class must be provided for PyTorch models")
        checkpoint = torch.load(str(model_path), **kwargs)
        model = model_class(**metadata.get('parameters', {}))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    else:  # Default: use joblib for scikit-learn and other Python objects
        model = joblib.load(model_path, **kwargs)
    
    return model, metadata

def update_metadata(
    model_path: Union[str, Path],
    metadata: Dict[str, Any],
    merge: bool = True
) -> None:
    """Update metadata for a saved model.
    
    Args:
        model_path: Path to the saved model
        metadata: New metadata to add/update
        merge: If True, merge with existing metadata. If False, replace it.
    """
    model_path = Path(model_path)
    
    # Check for metadata file
    meta_path = model_path.with_suffix('.json')
    if not meta_path.exists():
        meta_path = model_path.parent / f"{model_path.stem}_meta.json"
    
    # Load existing metadata if merging
    if merge and meta_path.exists():
        with open(meta_path, 'r') as f:
            existing_metadata = json.load(f)
        existing_metadata.update(metadata)
        metadata = existing_metadata
    
    # Save updated metadata
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
