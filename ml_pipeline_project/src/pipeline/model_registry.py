"""
Model Registry for managing model artifacts and metadata.

This module provides a centralized way to save, load, and track machine learning models
and their associated metadata in a structured way.
"""
import json
import joblib
import numpy as np
from pathlib import Path
from typing import Any, Dict, Optional, Union, List
from datetime import datetime
import shutil
import warnings

from ..config.settings import (
    UNSUPERVISED_MODELS_DIR,
    SUPERVISED_MODELS_DIR,
    PREPROCESSING_DIR,
    MODEL_VERSION,
    RANDOM_STATE
)

# Type aliases
PathLike = Union[str, Path]
ModelType = Any  # Can be sklearn, tensorflow, pytorch, etc.

class ModelRegistry:
    """Registry for managing model artifacts and metadata."""
    
    def __init__(self, root_dir: Optional[PathLike] = None):
        """Initialize the model registry.
        
        Args:
            root_dir: Base directory for model storage. If None, uses default from settings.
        """
        if root_dir is None:
            self.root_dir = Path(SUPERVISED_MODELS_DIR).parent
        else:
            self.root_dir = Path(root_dir)
        
        # Ensure directories exist
        self.unsupervised_dir = self.root_dir / 'unsupervised'
        self.supervised_dir = self.root_dir / 'supervised'
        self.preprocessing_dir = self.root_dir / 'preprocessing'
        
        for d in [self.unsupervised_dir, self.supervised_dir, self.preprocessing_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Initialize metadata files if they don't exist
        self.unsupervised_meta = self.unsupervised_dir / 'unsupervised_meta.json'
        self.supervised_meta = self.supervised_dir / 'supervised_meta.json'
        self.preprocessing_meta = self.preprocessing_dir / 'preprocessing_meta.json'
        
        for meta_file in [self.unsupervised_meta, self.supervised_meta, self.preprocessing_meta]:
            if not meta_file.exists():
                with open(meta_file, 'w') as f:
                    if meta_file == self.supervised_meta:
                        json.dump({"best_models": {}, "model_history": {}}, f, indent=2)
                    else:
                        json.dump({}, f, indent=2)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        return datetime.now().isoformat()
    
    def _load_metadata(self, meta_file: Path) -> Dict[str, Any]:
        """Load metadata from a JSON file."""
        if not meta_file.exists():
            return {}
        with open(meta_file, 'r') as f:
            return json.load(f)
    
    def _save_metadata(self, meta_file: Path, data: Dict[str, Any]) -> None:
        """Save metadata to a JSON file."""
        with open(meta_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def save_model(
        self,
        model: ModelType,
        model_name: str,
        model_type: str = 'supervised',
        metadata: Optional[Dict[str, Any]] = None,
        is_best: bool = False,
        **kwargs
    ) -> Path:
        """Save a model with metadata.
        
        Args:
            model: The model to save
            model_name: Name for the model (will be used in filename)
            model_type: Type of model ('supervised', 'unsupervised', or 'preprocessing')
            metadata: Additional metadata to store with the model
            is_best: Whether this is the best model of its type
            **kwargs: Additional arguments for model-specific saving
            
        Returns:
            Path to the saved model file
        """
        if metadata is None:
            metadata = {}
        
        # Add common metadata
        metadata.update({
            'saved_at': self._get_timestamp(),
            'model_version': MODEL_VERSION,
            'random_state': RANDOM_STATE,
            **metadata
        })
        
        # Determine save directory and filename
        if model_type == 'unsupervised':
            save_dir = self.unsupervised_dir
            meta_file = self.unsupervised_meta
        elif model_type == 'supervised':
            save_dir = self.supervised_dir
            meta_file = self.supervised_meta
        elif model_type == 'preprocessing':
            save_dir = self.preprocessing_dir
            meta_file = self.preprocessing_meta
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model_name}_{timestamp}.pkl"
        model_path = save_dir / filename
        
        # Save the model
        self._save_model_file(model, model_path, **kwargs)
        
        # Update metadata
        self._update_metadata(meta_file, model_type, model_name, filename, metadata, is_best)
        
        # If this is the best model, create/update symlink
        if is_best and model_type in ['supervised', 'unsupervised']:
            best_link = save_dir / f"best_{model_name}.pkl"
            if best_link.exists():
                best_link.unlink()
            best_link.symlink_to(filename)
        
        return model_path
    
    def _save_model_file(self, model: Any, path: Path, **kwargs) -> None:
        """Save a model to disk, handling different model types."""
        # Handle different model types
        if hasattr(model, 'save'):  # Keras model
            model.save(str(path))
        elif hasattr(model, 'save_pretrained'):  # HuggingFace model
            model.save_pretrained(path.parent, **kwargs)
        elif hasattr(model, 'save_model'):  # Some frameworks use save_model
            model.save_model(str(path))
        else:  # Default: use joblib
            joblib.dump(model, path, **kwargs)
    
    def _update_metadata(
        self,
        meta_file: Path,
        model_type: str,
        model_name: str,
        filename: str,
        metadata: Dict[str, Any],
        is_best: bool = False
    ) -> None:
        """Update the metadata file with information about the saved model."""
        meta = self._load_metadata(meta_file)
        
        if model_type == 'supervised':
            # Initialize model type entry if it doesn't exist
            if model_name not in meta['model_history']:
                meta['model_history'][model_name] = []
            
            # Add new entry
            entry = {
                'filename': filename,
                'timestamp': self._get_timestamp(),
                'is_best': is_best,
                'metrics': metadata.get('metrics', {}),
                'parameters': metadata.get('parameters', {})
            }
            meta['model_history'][model_name].append(entry)
            
            # Keep only the last 10 entries per model type
            meta['model_history'][model_name] = meta['model_history'][model_name][-10:]
            
            # Update best model if needed
            if is_best:
                meta['best_models'][model_name] = {
                    'filename': filename,
                    'metrics': metadata.get('metrics', {})
                }
                
        else:  # Unsupervised or preprocessing
            if model_name not in meta:
                meta[model_name] = []
            
            entry = {
                'filename': filename,
                'timestamp': self._get_timestamp(),
                'metadata': metadata
            }
            meta[model_name].append(entry)
            
            # Keep only the last 10 entries per model
            meta[model_name] = meta[model_name][-10:]
        
        # Save updated metadata
        self._save_metadata(meta_file, meta)
    
    def load_model(
        self,
        model_name: str,
        model_type: str = 'supervised',
        version: Optional[str] = None,
        best: bool = False
    ) -> Any:
        """Load a saved model.
        
        Args:
            model_name: Name of the model to load
            model_type: Type of model ('supervised', 'unsupervised', or 'preprocessing')
            version: Specific version to load (filename or timestamp). If None, loads latest.
            best: If True, load the best version of this model.
            
        Returns:
            The loaded model
        """
        if model_type == 'unsupervised':
            meta_file = self.unsupervised_meta
            model_dir = self.unsupervised_dir
        elif model_type == 'supervised':
            meta_file = self.supervised_meta
            model_dir = self.supervised_dir
        elif model_type == 'preprocessing':
            meta_file = self.preprocessing_meta
            model_dir = self.preprocessing_dir
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        meta = self._load_metadata(meta_file)
        
        if best and model_type == 'supervised':
            if model_name not in meta.get('best_models', {}):
                raise ValueError(f"No best model found for {model_name}")
            filename = meta['best_models'][model_name]['filename']
        elif version:
            # Find the specific version
            if model_type == 'supervised':
                entries = meta.get('model_history', {}).get(model_name, [])
            else:
                entries = meta.get(model_name, [])
            
            # Try to find by exact filename first
            filename = None
            for entry in entries:
                if entry.get('filename') == version or entry.get('timestamp') == version:
                    filename = entry['filename']
                    break
            
            if not filename:
                raise ValueError(f"No {model_type} model found with name '{model_name}' and version '{version}'")
        else:
            # Get the most recent version
            if model_type == 'supervised':
                entries = meta.get('model_history', {}).get(model_name, [])
            else:
                entries = meta.get(model_name, [])
            
            if not entries:
                raise ValueError(f"No {model_type} models found with name '{model_name}'")
            
            # Sort by timestamp (newest first)
            entries.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
            filename = entries[0]['filename']
        
        # Load the model
        model_path = model_dir / filename
        return self._load_model_file(model_path)
    
    def _load_model_file(self, path: Path) -> Any:
        """Load a model from disk, handling different file types."""
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        # Try to determine model type from extension
        if path.suffix in ['.h5', '.hdf5', '.tf', '.h5py']:
            if not TENSORFLOW_AVAILABLE:
                raise ImportError("TensorFlow is required to load this model")
            return tf.keras.models.load_model(str(path))
        elif path.suffix in ['.pt', '.pth', '.pth.tar', '.bin']:
            if not TORCH_AVAILABLE:
                raise ImportError("PyTorch is required to load this model")
            return torch.load(str(path))
        else:
            # Default: try joblib
            try:
                return joblib.load(path)
            except Exception as e:
                raise ValueError(f"Could not load model from {path}. Error: {str(e)}")
    
    def list_models(self, model_type: str = 'all') -> Dict[str, List[Dict[str, Any]]]:
        """List all available models.
        
        Args:
            model_type: Type of models to list ('supervised', 'unsupervised', 'preprocessing', or 'all')
            
        Returns:
            Dictionary mapping model types to lists of model information
        """
        result = {}
        
        if model_type in ['all', 'supervised']:
            meta = self._load_metadata(self.supervised_meta)
            result['supervised'] = []
            for model_name, entries in meta.get('model_history', {}).items():
                best_model = meta.get('best_models', {}).get(model_name, {})
                result['supervised'].append({
                    'name': model_name,
                    'versions': len(entries),
                    'best_version': best_model.get('filename') if best_model else None,
                    'best_metrics': best_model.get('metrics', {})
                })
        
        if model_type in ['all', 'unsupervised']:
            meta = self._load_metadata(self.unsupervised_meta)
            result['unsupervised'] = []
            for model_name, entries in meta.items():
                result['unsupervised'].append({
                    'name': model_name,
                    'versions': len(entries),
                    'latest_version': entries[-1]['filename'] if entries else None
                })
        
        if model_type in ['all', 'preprocessing']:
            meta = self._load_metadata(self.preprocessing_meta)
            result['preprocessing'] = []
            for model_name, entries in meta.items():
                result['preprocessing'].append({
                    'name': model_name,
                    'versions': len(entries),
                    'latest_version': entries[-1]['filename'] if entries else None
                })
        
        return result

# Global registry instance
registry = ModelRegistry()

def save_model(
    model: ModelType,
    model_name: str,
    model_type: str = 'supervised',
    metadata: Optional[Dict[str, Any]] = None,
    is_best: bool = False,
    **kwargs
) -> Path:
    """Save a model to the global registry."""
    return registry.save_model(
        model=model,
        model_name=model_name,
        model_type=model_type,
        metadata=metadata,
        is_best=is_best,
        **kwargs
    )

def load_model(
    model_name: str,
    model_type: str = 'supervised',
    version: Optional[str] = None,
    best: bool = False
) -> Any:
    """Load a model from the global registry."""
    return registry.load_model(
        model_name=model_name,
        model_type=model_type,
        version=version,
        best=best
    )

def list_models(model_type: str = 'all') -> Dict[str, List[Dict[str, Any]]]:
    """List all available models in the global registry."""
    return registry.list_models(model_type=model_type)
