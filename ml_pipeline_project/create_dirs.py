"""Utility script to create required directories."""
import os
from pathlib import Path

# Base directory
base_dir = Path(__file__).parent

# Data directories
data_dirs = [
    "data/raw",
    "data/processed",
    "data/labeled",
    "models/unsupervised",
    "models/supervised",
    "models/preprocessing",
    "notebooks"
]

# Create directories
for dir_name in data_dirs:
    dir_path = base_dir / dir_name
    dir_path.mkdir(parents=True, exist_ok=True)
    print(f"Created directory: {dir_path}")

# Create empty .gitkeep files in empty directories
for dir_name in data_dirs:
    dir_path = base_dir / dir_name
    gitkeep = dir_path / ".gitkeep"
    if not any(dir_path.iterdir()):  # If directory is empty
        gitkeep.touch()
        print(f"Created .gitkeep in: {dir_path}")

print("\nDirectory structure created successfully!")
