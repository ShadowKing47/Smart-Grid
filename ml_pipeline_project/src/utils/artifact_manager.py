"""
Artifact Manager for tracking and managing model artifacts.

This module provides functionality to track, version, and manage model artifacts,
including models, preprocessing steps, and evaluation metrics.
"""
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from datetime import datetime
import hashlib

from ..config.settings import (
    UNSUPERVISED_MODELS_DIR,
    SUPERVISED_MODELS_DIR,
    PREPROCESSING_DIR,
    MODEL_VERSION
)

class ArtifactManager:
    """Manages model artifacts and their metadata."""
    
    def __init__(self, root_dir: Optional[Path] = None):
        """Initialize the ArtifactManager.
        
        Args:
            root_dir: Root directory for storing artifacts. If None, uses default from settings.
        """
        if root_dir is None:
            self.root_dir = SUPERVISED_MODELS_DIR.parent
        else:
            self.root_dir = Path(root_dir)
        
        # Initialize directories
        self.dirs = {
            'unsupervised': self.root_dir / 'unsupervised',
            'supervised': self.root_dir / 'supervised',
            'preprocessing': self.root_dir / 'preprocessing'
        }
        
        # Create directories if they don't exist
        for dir_path in self.dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize metadata files
        self.metadata_files = {
            'unsupervised': self.dirs['unsupervised'] / 'unsupervised_meta.json',
            'supervised': self.dirs['supervised'] / 'supervised_meta.json',
            'preprocessing': self.dirs['preprocessing'] / 'preprocessing_meta.json'
        }
        
        # Initialize metadata
        self.metadata = {}
        for key, meta_file in self.metadata_files.items():
            self.metadata[key] = self._load_metadata(meta_file)
    
    def _load_metadata(self, filepath: Path) -> Dict:
        """Load metadata from a JSON file."""
        if filepath.exists():
            with open(filepath, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self, filepath: Path, data: Dict) -> None:
        """Save metadata to a JSON file."""
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def register_artifact(
        self,
        artifact_type: str,
        name: str,
        filepath: Path,
        metadata: Optional[Dict] = None,
        is_best: bool = False
    ) -> Dict:
        """Register a new artifact in the registry.
        
        Args:
            artifact_type: Type of artifact ('unsupervised', 'supervised', or 'preprocessing')
            name: Name of the artifact
            filepath: Path to the artifact file
            metadata: Additional metadata to store
            is_best: Whether this is the best version of this artifact
            
        Returns:
            The updated metadata for this artifact
        """
        if artifact_type not in self.metadata:
            raise ValueError(f"Unknown artifact type: {artifact_type}")
        
        if metadata is None:
            metadata = {}
        
        # Generate a unique ID for this artifact
        timestamp = datetime.now().isoformat()
        artifact_id = hashlib.md5(f"{name}_{timestamp}".encode()).hexdigest()
        
        # Create artifact entry
        artifact_entry = {
            'id': artifact_id,
            'name': name,
            'filepath': str(filepath.absolute()),
            'timestamp': timestamp,
            'version': MODEL_VERSION,
            'metadata': metadata,
            'is_best': is_best
        }
        
        # Update metadata
        if artifact_type == 'supervised':
            # For supervised models, we track history and best models
            if 'model_history' not in self.metadata[artifact_type]:
                self.metadata[artifact_type]['model_history'] = {}
            if 'best_models' not in self.metadata[artifact_type]:
                self.metadata[artifact_type]['best_models'] = {}
            
            # Add to history
            if name not in self.metadata[artifact_type]['model_history']:
                self.metadata[artifact_type]['model_history'][name] = []
            self.metadata[artifact_type]['model_history'][name].append(artifact_entry)
            
            # Update best model if needed
            if is_best:
                self.metadata[artifact_type]['best_models'][name] = artifact_entry
        else:
            # For other types, just maintain a list of artifacts by name
            if name not in self.metadata[artifact_type]:
                self.metadata[artifact_type][name] = []
            self.metadata[artifact_type][name].append(artifact_entry)
        
        # Save updated metadata
        self._save_metadata(
            self.metadata_files[artifact_type],
            self.metadata[artifact_type]
        )
        
        return artifact_entry
    
    def get_artifact(
        self,
        artifact_type: str,
        name: str,
        version: Optional[str] = None,
        best: bool = False
    ) -> Optional[Dict]:
        """Get information about a specific artifact.
        
        Args:
            artifact_type: Type of artifact
            name: Name of the artifact
            version: Specific version ID to get. If None, returns the latest.
            best: If True, get the best version of this artifact (supervised only)
            
        Returns:
            Dictionary with artifact information, or None if not found
        """
        if artifact_type not in self.metadata:
            return None
        
        if artifact_type == 'supervised':
            if best:
                return self.metadata[artifact_type].get('best_models', {}).get(name)
            
            if 'model_history' not in self.metadata[artifact_type]:
                return None
                
            if name not in self.metadata[artifact_type]['model_history']:
                return None
                
            history = self.metadata[artifact_type]['model_history'][name]
            if not history:
                return None
                
            if version:
                for artifact in history:
                    if artifact['id'] == version or artifact.get('version') == version:
                        return artifact
                return None
            else:
                # Return most recent
                return sorted(
                    history,
                    key=lambda x: x['timestamp'],
                    reverse=True
                )[0]
        else:
            if name not in self.metadata[artifact_type]:
                return None
                
            artifacts = self.metadata[artifact_type][name]
            if not artifacts:
                return None
                
            if version:
                for artifact in artifacts:
                    if artifact['id'] == version or artifact.get('version') == version:
                        return artifact
                return None
            else:
                # Return most recent
                return sorted(
                    artifacts,
                    key=lambda x: x['timestamp'],
                    reverse=True
                )[0]
    
    def list_artifacts(
        self,
        artifact_type: Optional[str] = None,
        name: Optional[str] = None
    ) -> Dict[str, Any]:
        """List all artifacts of the specified type(s).
        
        Args:
            artifact_type: Type of artifacts to list, or None for all
            name: If provided, only return artifacts with this name
            
        Returns:
            Dictionary mapping artifact types to lists of artifact information
        """
        result = {}
        
        types_to_check = [artifact_type] if artifact_type else self.metadata.keys()
        
        for atype in types_to_check:
            if atype not in self.metadata:
                continue
                
            if atype == 'supervised':
                # Handle supervised models specially
                result[atype] = {}
                
                # Add best models
                result[atype]['best_models'] = self.metadata[atype].get('best_models', {})
                
                # Add model history
                history = {}
                for model_name, versions in self.metadata[atype].get('model_history', {}).items():
                    if name and model_name != name:
                        continue
                    history[model_name] = {
                        'versions': len(versions),
                        'latest': max(versions, key=lambda x: x['timestamp']),
                        'best': self.metadata[atype].get('best_models', {}).get(model_name)
                    }
                result[atype]['model_history'] = history
            else:
                # For other types, just return the list of artifacts
                artifacts = {}
                for art_name, versions in self.metadata[atype].items():
                    if name and art_name != name:
                        continue
                    artifacts[art_name] = {
                        'versions': len(versions),
                        'latest': max(versions, key=lambda x: x['timestamp'])
                    }
                result[atype] = artifacts
        
        return result
    
    def cleanup_old_versions(
        self,
        artifact_type: str,
        name: str,
        keep: int = 3
    ) -> List[Dict]:
        """Remove old versions of an artifact, keeping only the specified number.
        
        Args:
            artifact_type: Type of artifact
            name: Name of the artifact
            keep: Number of most recent versions to keep
            
        Returns:
            List of deleted artifact entries
        """
        if artifact_type not in self.metadata:
            return []
        
        deleted = []
        
        if artifact_type == 'supervised':
            if 'model_history' not in self.metadata[artifact_type]:
                return []
                
            if name not in self.metadata[artifact_type]['model_history']:
                return []
                
            history = self.metadata[artifact_type]['model_history'][name]
            if len(history) <= keep:
                return []
                
            # Sort by timestamp (newest first)
            history.sort(key=lambda x: x['timestamp'], reverse=True)
            
            # Keep the most recent 'keep' versions
            to_keep = history[:keep]
            to_delete = history[keep:]
            
            # Update metadata
            self.metadata[artifact_type]['model_history'][name] = to_keep
            
            # Delete files
            for artifact in to_delete:
                try:
                    filepath = Path(artifact['filepath'])
                    if filepath.exists():
                        if filepath.is_file():
                            filepath.unlink()
                        else:
                            shutil.rmtree(filepath)
                    deleted.append(artifact)
                except Exception as e:
                    print(f"Error deleting {artifact['filepath']}: {e}")
        else:
            if name not in self.metadata[artifact_type]:
                return []
                
            artifacts = self.metadata[artifact_type][name]
            if len(artifacts) <= keep:
                return []
                
            # Sort by timestamp (newest first)
            artifacts.sort(key=lambda x: x['timestamp'], reverse=True)
            
            # Keep the most recent 'keep' versions
            to_keep = artifacts[:keep]
            to_delete = artifacts[keep:]
            
            # Update metadata
            self.metadata[artifact_type][name] = to_keep
            
            # Delete files
            for artifact in to_delete:
                try:
                    filepath = Path(artifact['filepath'])
                    if filepath.exists():
                        if filepath.is_file():
                            filepath.unlink()
                        else:
                            shutil.rmtree(filepath)
                    deleted.append(artifact)
                except Exception as e:
                    print(f"Error deleting {artifact['filepath']}: {e}")
        
        # Save updated metadata
        self._save_metadata(
            self.metadata_files[artifact_type],
            self.metadata[artifact_type]
        )
        
        return deleted

# Global instance for convenience
artifact_manager = ArtifactManager()
