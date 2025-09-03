"""
Data Manager for handling data versioning and pipeline stages.

This module provides functionality to manage data through different stages
of the ML pipeline while maintaining data integrity and versioning.
"""
import os
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union, List
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
import hashlib

from ..config.settings import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    LABELED_DATA_DIR,
    RANDOM_STATE
)

@dataclass
class DataVersion:
    """Represents a versioned dataset in the pipeline."""
    name: str
    version: str
    timestamp: str
    source: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'name': self.name,
            'version': self.version,
            'timestamp': self.timestamp,
            'source': self.source,
            'metadata': self.metadata or {}
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataVersion':
        """Create from dictionary."""
        return cls(**data)

class DataManager:
    """Manages data through different stages of the ML pipeline."""
    
    def __init__(self, base_dir: Optional[Path] = None):
        """Initialize the DataManager.
        
        Args:
            base_dir: Base directory for data. If None, uses default from settings.
        """
        self.base_dir = base_dir or Path(RAW_DATA_DIR).parent
        self.raw_dir = self.base_dir / 'raw'
        self.processed_dir = self.base_dir / 'processed'
        self.labeled_dir = self.base_dir / 'labeled'
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.labeled_dir.mkdir(parents=True, exist_ok=True)
    
    def _generate_version(self) -> str:
        """Generate a version string based on current timestamp."""
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def _generate_checksum(self, filepath: Path) -> str:
        """Generate MD5 checksum for a file."""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _save_metadata(self, filepath: Path, metadata: Dict[str, Any]) -> None:
        """Save metadata to a JSON file."""
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _load_metadata(self, filepath: Path) -> Dict[str, Any]:
        """Load metadata from a JSON file."""
        if not filepath.exists():
            return {}
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def save_raw_data(
        self,
        data: Union[pd.DataFrame, str, Path],
        name: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> DataVersion:
        """Save raw data to the raw data directory.
        
        Args:
            data: DataFrame or path to the data file
            name: Name of the dataset
            metadata: Additional metadata to store
            
        Returns:
            DataVersion object with version information
        """
        version = self._generate_version()
        filename = f"{name}_{version}.parquet"
        filepath = self.raw_dir / filename
        
        # Save the data
        if isinstance(data, (str, Path)):
            # If it's a file path, copy it to the raw directory
            shutil.copy2(data, filepath)
        elif isinstance(data, pd.DataFrame):
            # If it's a DataFrame, save it as parquet
            data.to_parquet(filepath, index=False)
        else:
            raise ValueError("Unsupported data type. Must be DataFrame or file path.")
        
        # Create and save metadata
        checksum = self._generate_checksum(filepath)
        version_info = DataVersion(
            name=name,
            version=version,
            timestamp=datetime.now().isoformat(),
            source=str(filepath.relative_to(self.base_dir)),
            metadata={
                'checksum': checksum,
                'original_columns': list(data.columns) if hasattr(data, 'columns') else None,
                'shape': data.shape if hasattr(data, 'shape') else None,
                **(metadata or {})
            }
        )
        
        # Save version info
        meta_file = filepath.with_suffix('.json')
        self._save_metadata(meta_file, version_info.to_dict())
        
        return version_info
    
    def process_data(
        self,
        input_name: str,
        process_fn: callable,
        output_name: Optional[str] = None,
        version: Optional[str] = None,
        **process_kwargs
    ) -> DataVersion:
        """Process data and save to the processed directory.
        
        Args:
            input_name: Name of the input dataset
            process_fn: Function that takes a DataFrame and returns a processed DataFrame
            output_name: Name for the output dataset (default: input_name + '_processed')
            version: Specific version to process (default: latest)
            **process_kwargs: Additional arguments to pass to process_fn
            
        Returns:
            DataVersion object with version information
        """
        # Find the input file
        if version:
            input_file = self.raw_dir / f"{input_name}_{version}.parquet"
        else:
            # Find the latest version
            versions = sorted(
                [f for f in self.raw_dir.glob(f"{input_name}_*.parquet")],
                key=os.path.getmtime,
                reverse=True
            )
            if not versions:
                raise FileNotFoundError(f"No files found for dataset: {input_name}")
            input_file = versions[0]
        
        # Load the input data
        data = pd.read_parquet(input_file)
        
        # Process the data
        processed_data = process_fn(data, **process_kwargs)
        
        # Determine output name
        if output_name is None:
            output_name = f"{input_name}_processed"
        
        # Save the processed data
        version = self._generate_version()
        output_file = self.processed_dir / f"{output_name}_{version}.parquet"
        processed_data.to_parquet(output_file, index=False)
        
        # Create and save metadata
        checksum = self._generate_checksum(output_file)
        version_info = DataVersion(
            name=output_name,
            version=version,
            timestamp=datetime.now().isoformat(),
            source=str(input_file.relative_to(self.base_dir)),
            metadata={
                'checksum': checksum,
                'processing_function': process_fn.__name__,
                'processing_parameters': process_kwargs,
                'input_columns': list(data.columns),
                'output_columns': list(processed_data.columns),
                'input_shape': data.shape,
                'output_shape': processed_data.shape
            }
        )
        
        # Save version info
        meta_file = output_file.with_suffix('.json')
        self._save_metadata(meta_file, version_info.to_dict())
        
        return version_info
    
    def save_labeled_data(
        self,
        data: pd.DataFrame,
        name: str,
        input_version: str,
        label_columns: List[str],
        labeling_method: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> DataVersion:
        """Save labeled data to the labeled directory.
        
        Args:
            data: DataFrame containing the labeled data
            name: Name of the dataset
            input_version: Version of the input data used for labeling
            label_columns: List of column names containing labels
            labeling_method: Method used for labeling
            metadata: Additional metadata to store
            
        Returns:
            DataVersion object with version information
        """
        version = self._generate_version()
        filename = f"{name}_labeled_{version}.parquet"
        filepath = self.labeled_dir / filename
        
        # Save the data
        data.to_parquet(filepath, index=False)
        
        # Create and save metadata
        checksum = self._generate_checksum(filepath)
        version_info = DataVersion(
            name=f"{name}_labeled",
            version=version,
            timestamp=datetime.now().isoformat(),
            source=f"processed/{name}_{input_version}.parquet",
            metadata={
                'checksum': checksum,
                'label_columns': label_columns,
                'labeling_method': labeling_method,
                'feature_columns': [col for col in data.columns if col not in label_columns],
                'num_samples': len(data),
                'class_distribution': {col: data[col].value_counts().to_dict() 
                                    for col in label_columns if data[col].dtype in ['object', 'category']},
                **(metadata or {})
            }
        )
        
        # Save version info
        meta_file = filepath.with_suffix('.json')
        self._save_metadata(meta_file, version_info.to_dict())
        
        return version_info
    
    def get_latest_version(self, name: str, stage: str = 'raw') -> Optional[DataVersion]:
        """Get the latest version of a dataset.
        
        Args:
            name: Name of the dataset
            stage: Stage of the data ('raw', 'processed', or 'labeled')
            
        Returns:
            DataVersion object or None if not found
        """
        if stage == 'raw':
            dir_path = self.raw_dir
            pattern = f"{name}_*.parquet"
        elif stage == 'processed':
            dir_path = self.processed_dir
            pattern = f"{name}_*.parquet"
        elif stage == 'labeled':
            dir_path = self.labeled_dir
            pattern = f"{name}_labeled_*.parquet"
        else:
            raise ValueError(f"Invalid stage: {stage}. Must be 'raw', 'processed', or 'labeled'.")
        
        # Find all matching files
        files = list(dir_path.glob(pattern))
        if not files:
            return None
        
        # Sort by version (newest first)
        files.sort(key=os.path.getmtime, reverse=True)
        
        # Load metadata
        meta_file = files[0].with_suffix('.json')
        if not meta_file.exists():
            return None
            
        return DataVersion.from_dict(self._load_metadata(meta_file))
    
    def load_dataset(
        self,
        name: str,
        stage: str = 'raw',
        version: Optional[str] = None
    ) -> pd.DataFrame:
        """Load a dataset from the specified stage.
        
        Args:
            name: Name of the dataset
            stage: Stage of the data ('raw', 'processed', or 'labeled')
            version: Specific version to load (default: latest)
            
        Returns:
            Loaded DataFrame
        """
        if stage == 'raw':
            dir_path = self.raw_dir
            pattern = f"{name}_{version}.parquet" if version else f"{name}_*.parquet"
        elif stage == 'processed':
            dir_path = self.processed_dir
            pattern = f"{name}_{version}.parquet" if version else f"{name}_*.parquet"
        elif stage == 'labeled':
            dir_path = self.labeled_dir
            pattern = f"{name}_labeled_{version}.parquet" if version else f"{name}_labeled_*.parquet"
        else:
            raise ValueError(f"Invalid stage: {stage}. Must be 'raw', 'processed', or 'labeled'.")
        
        # Find the file
        files = list(dir_path.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No {stage} data found for {name} (version: {version or 'latest'})")
        
        # If no specific version, get the latest
        if not version:
            files.sort(key=os.path.getmtime, reverse=True)
        
        # Load the data
        return pd.read_parquet(files[0])

# Global instance for convenience
data_manager = DataManager()
