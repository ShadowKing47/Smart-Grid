"""
Example usage of the Data Science Pipeline.

This script demonstrates how to use the pipeline with sample data.
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_blobs

# Add project root to path
project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.pipeline.main_pipeline import DataSciencePipeline
from src.config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR, LABELED_DATA_DIR

def generate_sample_data(n_samples=1000, n_features=5, n_centers=3, random_state=42):
    """Generate sample data for demonstration."""
    # Generate synthetic data
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_centers,
        cluster_std=1.5,
        random_state=random_state
    )
    
    # Add some noise and missing values
    rng = np.random.RandomState(random_state)
    X = X * (1 + 0.1 * rng.randn(*X.shape))  # Add some noise
    
    # Add missing values (5% of values)
    mask = rng.rand(*X.shape) < 0.05
    X[mask] = np.nan
    
    # Convert to DataFrame
    feature_columns = [f"feature_{i+1}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_columns)
    
    # Add target column if needed
    df['target'] = y
    
    return df

def main():
    """Run the example pipeline."""
    print("🚀 Starting Data Science Pipeline Example")
    
    # Create directories if they don't exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(LABELED_DATA_DIR, exist_ok=True)
    
    # Generate and save sample data
    print("\n📊 Generating sample data...")
    sample_data = generate_sample_data(n_samples=1000, n_features=5, n_centers=3)
    data_path = os.path.join(RAW_DATA_DIR, "sample_data.csv")
    sample_data.to_csv(data_path, index=False)
    print(f"✅ Sample data saved to: {data_path}")
    
    # Initialize pipeline
    print("\n🔧 Initializing pipeline...")
    pipeline = DataSciencePipeline(
        data_path=data_path,
        target_column='target'  # Optional
    )
    
    # Run the full pipeline
    print("\n🔄 Running full pipeline...")
    labeled_data = pipeline.run_pipeline()
    
    # Save results
    output_path = os.path.join(LABELED_DATA_DIR, "labeled_results.csv")
    labeled_data.to_csv(output_path, index=False)
    print(f"\n✅ Pipeline completed! Results saved to: {output_path}")
    
    # Show some results
    print("\n📋 Results Preview:")
    print(labeled_data[['assigned_label', 'confidence_score']].head())
    
    # Basic statistics
    print("\n📊 Label Distribution:")
    print(labeled_data['assigned_label'].value_counts())
    
    print("\n✨ Example completed successfully!")

if __name__ == "__main__":
    import sys
    main()
