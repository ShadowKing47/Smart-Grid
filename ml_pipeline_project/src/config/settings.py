"""Configuration settings for the data science pipeline."""
from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project Directories
ROOT_DIR = Path(__file__).parent.parent.parent
DATA_DIR = ROOT_DIR / 'data'
MODELS_DIR = ROOT_DIR / 'models'
NOTEBOOKS_DIR = ROOT_DIR / 'notebooks'

# Data Paths
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
LABELED_DATA_DIR = DATA_DIR / 'labeled'

# Model Paths
UNSUPERVISED_MODELS_DIR = MODELS_DIR / 'unsupervised'
SUPERVISED_MODELS_DIR = MODELS_DIR / 'supervised'
PREPROCESSING_DIR = MODELS_DIR / 'preprocessing'

# Metadata files
MODEL_METADATA_FILE = 'model_metadata.json'
UNSUPERVISED_METADATA = UNSUPERVISED_MODELS_DIR / 'unsupervised_meta.json'
SUPERVISED_METADATA = SUPERVISED_MODELS_DIR / 'supervised_meta.json'
PREPROCESSING_METADATA = PREPROCESSING_DIR / 'preprocessing_meta.json'

# Create directories if they don't exist
for directory in [
    RAW_DATA_DIR, PROCESSED_DATA_DIR, LABELED_DATA_DIR,
    UNSUPERVISED_MODELS_DIR, SUPERVISED_MODELS_DIR, PREPROCESSING_DIR,
    NOTEBOOKS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

# Pipeline Configuration
RANDOM_STATE = 42
MODEL_VERSION = '1.0.0'

# Model serialization settings
MODEL_SAVE_FORMAT = 'joblib'  # 'joblib', 'pickle', 'h5', 'pytorch'
COMPRESSION_LEVEL = 3  # For joblib compression (0-9)

# Feature engineering
NUMERIC_FEATURES = None  # Will be set based on data
CATEGORICAL_FEATURES = None  # Will be set based on data
TARGET_COLUMN = 'target'  # Default, can be overridden

# Clustering Configuration
MAX_CLUSTERS = 10
MIN_CLUSTER_SIZE = 5

# Anomaly detection
CONTAMINATION = 0.05  # Default contamination parameter for anomaly detection

# File handling
ALLOWED_EXTENSIONS = {'.csv', '.parquet', '.feather', '.xlsx', '.xls'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

# Model metadata schema
MODEL_METADATA_SCHEMA = {
    'required': ['model_type', 'timestamp', 'version'],
    'properties': {
        'model_type': {'type': 'string'},
        'timestamp': {'type': 'string', 'format': 'date-time'},
        'version': {'type': 'string'},
        'metrics': {'type': 'object'},
        'parameters': {'type': 'object'},
        'input_shape': {'type': 'array', 'items': {'type': 'integer'}},
        'output_shape': {'type': 'array', 'items': {'type': 'integer'}},
        'classes_': {'type': 'array'},
        'feature_names_in_': {'type': 'array', 'items': {'type': 'string'}},
        'n_features_in_': {'type': 'integer'}
    }
}

# Streamlit app config
APP_TITLE = "Data Science Pipeline"
APP_DESCRIPTION = "An end-to-end data science pipeline for clustering and anomaly detection"

# Model registry
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {}

# Initialize model metadata files if they don't exist
for meta_file, default_content in [
    (UNSUPERVISED_METADATA, {}),
    (SUPERVISED_METADATA, {'best_models': {}, 'model_history': {}}),
    (PREPROCESSING_METADATA, {})
]:
    if not meta_file.exists():
        with open(meta_file, 'w') as f:
            import json
            json.dump(default_content, f, indent=2)

def get_model_path(model_type: str, model_name: str) -> Path:
    """Get the path to save/load a model based on its type and name."""
    if model_type == 'unsupervised':
        return UNSUPERVISED_MODELS_DIR / f"{model_name}.pkl"
    elif model_type == 'supervised':
        return SUPERVISED_MODELS_DIR / f"{model_name}.pkl"
    elif model_type == 'preprocessing':
        return PREPROCESSING_DIR / f"{model_name}.pkl"
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def update_model_registry(model_type: str, model_name: str, metadata: Dict[str, Any]) -> None:
    """Update the in-memory model registry."""
    if model_type not in MODEL_REGISTRY:
        MODEL_REGISTRY[model_type] = {}
    MODEL_REGISTRY[model_type][model_name] = metadata
