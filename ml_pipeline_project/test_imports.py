"""Test script to verify all imports work correctly."""
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    # Test core imports
    import numpy as np
    import pandas as pd
    from sklearn.datasets import make_blobs
    
    # Test local imports
    from src.config import settings
    from src.preprocessing import RobustImputer, RobustFeatureScaler, Winsorizer
    from src.unsupervised import GMMClusterer, HDBSCANClusterer, AnomalyDetector
    from src.labeling import HybridLabeler
    from src.pipeline import DataSciencePipeline
    
    print("✅ All imports successful!")
    
    # Generate test data
    X, _ = make_blobs(n_samples=100, n_features=5, centers=3, random_state=42)
    
    # Test preprocessing
    print("\nTesting preprocessing...")
    scaler = RobustFeatureScaler()
    X_scaled = scaler.fit_transform(X)
    print(f"Data shape: {X_scaled.shape}, Mean: {np.mean(X_scaled, axis=0)[0]:.2f}, Std: {np.std(X_scaled, axis=0)[0]:.2f}")
    
    # Test clustering
    print("\nTesting clustering...")
    gmm = GMMClusterer(max_components=3)
    gmm_probs = gmm.fit_predict(X_scaled)
    print(f"GMM probabilities shape: {gmm_probs.shape}")
    
    # Test pipeline
    print("\nTesting pipeline...")
    pipeline = DataSciencePipeline()
    pipeline.X = X_scaled
    gmm_probs, hdbscan_labels = pipeline.cluster_data()
    print(f"GMM probs shape: {gmm_probs.shape}, HDBSCAN labels: {np.unique(hdbscan_labels)}")
    
    print("\n✅ All tests passed!")
    
except ImportError as e:
    print(f"❌ Import error: {e}")
    raise
