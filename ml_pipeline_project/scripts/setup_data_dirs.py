"""
Script to set up data directories with proper permissions.

This script ensures that all required data directories exist and have the correct permissions.
It should be run whenever setting up a new environment or resetting the data structure.
"""
import os
import stat
from pathlib import Path
from src.config import settings

def setup_data_directories():
    """Create data directories with appropriate permissions."""
    # Define directories and their permissions
    directories = {
        settings.RAW_DATA_DIR: 0o750,  # Read/execute for owner and group, none for others
        settings.PROCESSED_DATA_DIR: 0o770,  # Read/write/execute for owner and group
        settings.LABELED_DATA_DIR: 0o770,
        settings.UNSUPERVISED_MODELS_DIR: 0o750,
        settings.SUPERVISED_MODELS_DIR: 0o750,
        settings.PREPROCESSING_DIR: 0o750,
        settings.NOTEBOOKS_DIR: 0o755  # Read/execute for all, write for owner
    }
    
    # Create each directory with appropriate permissions
    for directory, mode in directories.items():
        try:
            # Create directory if it doesn't exist
            directory.mkdir(parents=True, exist_ok=True)
            
            # Set permissions
            os.chmod(directory, mode)
            
            # Set group ownership (Unix-like systems only)
            if hasattr(os, 'chown'):
                # Get the current user's group ID
                gid = os.getgid()
                os.chown(directory, -1, gid)  # -1 means don't change owner
            
            print(f"Created/validated directory: {directory}")
            
        except Exception as e:
            print(f"Error setting up directory {directory}: {e}")
    
    # Create a README in the data directory
    readme_path = settings.DATA_DIR / "README.md"
    if not readme_path.exists():
        readme_content = """# Data Directory Structure

This directory contains the following subdirectories for the ML pipeline:

## raw/
- **Purpose**: Store original, unmodified data files
- **Permissions**: Read-only for training scripts
- **Naming**: `dataset_<timestamp>.<ext>`
- **Notes**: Never modify files in this directory

## processed/
- **Purpose**: Store cleaned and preprocessed data
- **Permissions**: Read/write for preprocessing scripts
- **Naming**: `dataset_processed_<timestamp>.<ext>`
- **Notes**: Each preprocessing step should create a new version

## labeled/
- **Purpose**: Store datasets with labels
- **Permissions**: Read/write for labeling pipeline
- **Naming**: `dataset_labeled_<timestamp>.<ext>`
- **Notes**: Includes both original features and generated labels

## models/
- **supervised/**: Trained supervised learning models
- **unsupervised/**: Unsupervised learning models
- **preprocessing/**: Fitted preprocessing objects

## notebooks/
- **Purpose**: Jupyter notebooks for exploration and analysis
- **Permissions**: Read/write for all users
"""
        with open(readme_path, 'w') as f:
            f.write(readme_content)
        print(f"Created README: {readme_path}")

if __name__ == "__main__":
    print("Setting up data directories...")
    setup_data_directories()
    print("Setup complete.")
