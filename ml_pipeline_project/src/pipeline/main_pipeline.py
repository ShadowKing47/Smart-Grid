"""Main pipeline for the data science workflow."""
import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from joblib import dump, load

# Import local modules
from src.preprocessing.imputer import RobustImputer
from src.preprocessing.scaler import RobustFeatureScaler
from src.preprocessing.outlier import Winsorizer, OutlierDetector
from src.unsupervised.cluster_gmm import GMMClusterer
from src.unsupervised.cluster_hdbscan import HDBSCANClusterer
from src.unsupervised.anomaly_iforest import AnomalyDetector
from src.labeling.hybrid_labeler import HybridLabeler
from src.config.settings import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, LABELED_DATA_DIR,
    UNSUPERVISED_MODELS_DIR, SUPERVISED_MODELS_DIR, PREPROCESSING_DIR,
    RANDOM_STATE, TEST_SIZE, N_JOBS, HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES, GMM_MAX_COMPONENTS, ISOLATION_FOREST_CONTAMINATION,
    WINSOR_LIMITS
)

class DataSciencePipeline:
    """
    End-to-end data science pipeline for clustering and classification.
    """
    
    def __init__(self, data_path: Optional[str] = None, target_column: Optional[str] = None):
        """
        Initialize the pipeline.
        
        Parameters:
        -----------
        data_path : str, optional
            Path to the input data file.
        target_column : str, optional
            Name of the target column if it exists.
        """
        self.data_path = data_path
        self.target_column = target_column
        self.X = None
        self.y = None
        self.feature_names = None
        self.preprocessing_pipeline = None
        self.gmm = None
        self.hdbscan = None
        self.anomaly_detector = None
        self.labeler = None
        self.labeled_data = None
        
    def load_data(self) -> None:
        """Load and prepare the data."""
        if not self.data_path or not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
            
        # Read data
        if self.data_path.endswith('.csv'):
            df = pd.read_csv(self.data_path)
        elif self.data_path.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(self.data_path)
        elif self.data_path.endswith('.parquet'):
            df = pd.read_parquet(self.data_path)
        else:
            raise ValueError("Unsupported file format. Please provide a CSV, Excel, or Parquet file.")
        
        # Store feature names
        self.feature_names = [col for col in df.columns if col != self.target_column]
        
        # Separate features and target if target column is provided
        if self.target_column and self.target_column in df.columns:
            self.X = df.drop(columns=[self.target_column]).values
            self.y = df[self.target_column].values
        else:
            self.X = df.values
            self.y = None
    
    def preprocess_data(self) -> None:
        """Preprocess the data."""
        if self.X is None:
            raise ValueError("Data not loaded. Call load_data() first.")
            
        # Create preprocessing pipeline
        self.preprocessing_pipeline = Pipeline([
            ('winsorize', Winsorizer(limits=WINSOR_LIMITS)),
            ('imputer', RobustImputer(strategy='median')),
            ('scaler', RobustFeatureScaler())
        ])
        
        # Apply preprocessing
        self.X = self.preprocessing_pipeline.fit_transform(self.X)
    
    def cluster_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply clustering algorithms to the data.
        
        Returns:
        --------
        gmm_labels : ndarray
            Cluster labels from GMM.
        hdbscan_labels : ndarray
            Cluster labels from HDBSCAN.
        """
        if self.X is None:
            raise ValueError("Data not preprocessed. Call preprocess_data() first.")
        
        # Initialize and fit GMM
        self.gmm = GMMClusterer(
            max_components=GMM_MAX_COMPONENTS,
            random_state=RANDOM_STATE
        )
        gmm_labels = self.gmm.fit_predict(self.X)
        gmm_probs = self.gmm.predict_proba(self.X)
        
        # Initialize and fit HDBSCAN
        self.hdbscan = HDBSCANClusterer(
            min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
            min_samples=HDBSCAN_MIN_SAMPLES,
            random_state=RANDOM_STATE
        )
        hdbscan_labels = self.hdbscan.fit_predict(self.X)
        
        return gmm_probs, hdbscan_labels
    
    def detect_anomalies(self) -> np.ndarray:
        """
        Detect anomalies in the data.
        
        Returns:
        --------
        anomaly_scores : ndarray
            Anomaly scores for each data point.
        """
        if self.X is None:
            raise ValueError("Data not preprocessed. Call preprocess_data() first.")
            
        # Initialize and fit anomaly detector
        self.anomaly_detector = AnomalyDetector(
            contamination=ISOLATION_FOREST_CONTAMINATION,
            random_state=RANDOM_STATE
        )
        anomaly_scores = self.anomaly_detector.fit_predict(self.X)
        
        return anomaly_scores
    
    def generate_labels(self, gmm_probs: np.ndarray, hdbscan_labels: np.ndarray, 
                       anomaly_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate hybrid labels using clustering and anomaly detection results.
        
        Parameters:
        -----------
        gmm_probs : ndarray
            Cluster probabilities from GMM.
        hdbscan_labels : ndarray
            Cluster labels from HDBSCAN.
        anomaly_scores : ndarray
            Anomaly scores for each data point.
            
        Returns:
        --------
        labels : ndarray
            Hybrid labels.
        confidence_scores : ndarray
            Confidence scores for the labels.
        """
        # Initialize and fit hybrid labeler
        self.labeler = HybridLabeler(min_confidence=0.7)
        
        # Combine GMM and HDBSCAN results
        # Here we use GMM probabilities and HDBSCAN labels as an example
        # You can customize this based on your needs
        combined_probs = gmm_probs.copy()
        
        # Adjust probabilities based on HDBSCAN noise points
        noise_mask = hdbscan_labels == -1
        if np.any(noise_mask):
            combined_probs[noise_mask] *= 0.5  # Reduce confidence for noise points
        
        # Generate labels
        labels, confidence_scores = self.labeler.fit_transform(
            cluster_probs=combined_probs,
            anomaly_scores=anomaly_scores,
            cluster_labels=np.argmax(combined_probs, axis=1)
        )
        
        return labels, confidence_scores
    
    def run_pipeline(self) -> pd.DataFrame:
        """
        Run the complete pipeline.
        
        Returns:
        --------
        labeled_data : pd.DataFrame
            DataFrame containing the original data with assigned labels and confidence scores.
        """
        # Step 1: Load data
        print("Loading data...")
        self.load_data()
        
        # Step 2: Preprocess data
        print("Preprocessing data...")
        self.preprocess_data()
        
        # Step 3: Apply clustering
        print("Applying clustering algorithms...")
        gmm_probs, hdbscan_labels = self.cluster_data()
        
        # Step 4: Detect anomalies
        print("Detecting anomalies...")
        anomaly_scores = self.detect_anomalies()
        
        # Step 5: Generate hybrid labels
        print("Generating hybrid labels...")
        labels, confidence_scores = self.generate_labels(gmm_probs, hdbscan_labels, anomaly_scores)
        
        # Create labeled dataset
        labeled_data = pd.DataFrame(self.X, columns=[f"feature_{i}" for i in range(self.X.shape[1])])
        labeled_data['assigned_label'] = labels
        labeled_data['confidence_score'] = confidence_scores
        
        # Add original data if available
        if hasattr(self, 'original_data'):
            labeled_data = pd.concat([self.original_data.reset_index(drop=True), labeled_data], axis=1)
        
        self.labeled_data = labeled_data
        return labeled_data
    
    def save_results(self, output_dir: Optional[str] = None) -> None:
        """
        Save the pipeline results.
        
        Parameters:
        -----------
        output_dir : str, optional
            Directory to save the results. If None, uses default locations.
        """
        if output_dir is None:
            output_dir = LABELED_DATA_DIR
            
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Save labeled data
        if self.labeled_data is not None:
            output_path = os.path.join(output_dir, 'labeled_data.csv')
            self.labeled_data.to_csv(output_path, index=False)
            print(f"Labeled data saved to {output_path}")
        
        # Save models
        if self.preprocessing_pipeline is not None:
            dump(self.preprocessing_pipeline, os.path.join(PREPROCESSING_DIR, 'preprocessing_pipeline.joblib'))
            
        if self.gmm is not None:
            dump(self.gmm, os.path.join(UNSUPERVISED_MODELS_DIR, 'gmm_model.joblib'))
            
        if self.hdbscan is not None:
            dump(self.hdbscan, os.path.join(UNSUPERVISED_MODELS_DIR, 'hdbscan_model.joblib'))
            
        if self.anomaly_detector is not None:
            dump(self.anomaly_detector, os.path.join(UNSUPERVISED_MODELS_DIR, 'anomaly_detector.joblib'))
            
        if self.labeler is not None:
            dump(self.labeler, os.path.join(UNSUPERVISED_MODELS_DIR, 'hybrid_labeler.joblib'))
    
    def load_models(self, model_dir: Optional[str] = None) -> None:
        """
        Load trained models.
        
        Parameters:
        -----------
        model_dir : str, optional
            Directory containing the saved models.
        """
        if model_dir is None:
            model_dir = UNSUPERVISED_MODELS_DIR
            
        # Load models if they exist
        preprocessing_path = os.path.join(PREPROCESSING_DIR, 'preprocessing_pipeline.joblib')
        gmm_path = os.path.join(model_dir, 'gmm_model.joblib')
        hdbscan_path = os.path.join(model_dir, 'hdbscan_model.joblib')
        anomaly_path = os.path.join(model_dir, 'anomaly_detector.joblib')
        labeler_path = os.path.join(model_dir, 'hybrid_labeler.joblib')
        
        if os.path.exists(preprocessing_path):
            self.preprocessing_pipeline = load(preprocessing_path)
            
        if os.path.exists(gmm_path):
            self.gmm = load(gmm_path)
            
        if os.path.exists(hdbscan_path):
            self.hdbscan = load(hdbscan_path)
            
        if os.path.exists(anomaly_path):
            self.anomaly_detector = load(anomaly_path)
            
        if os.path.exists(labeler_path):
            self.labeler = load(labeler_path)
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict labels for new data.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            New data to predict.
            
        Returns:
        --------
        labels : ndarray
            Predicted labels.
        confidence_scores : ndarray
            Confidence scores for the predictions.
        """
        if self.preprocessing_pipeline is None or self.labeler is None:
            raise ValueError("Models not loaded or trained. Call load_models() or run_pipeline() first.")
            
        # Preprocess the data
        X_processed = self.preprocessing_pipeline.transform(X)
        
        # Get cluster probabilities from GMM
        if self.gmm is not None:
            gmm_probs = self.gmm.predict_proba(X_processed)
        else:
            raise ValueError("GMM model not found.")
            
        # Get anomaly scores
        if self.anomaly_detector is not None:
            anomaly_scores = self.anomaly_detector.decision_function(X_processed)
        else:
            anomaly_scores = np.zeros(len(X_processed))
            
        # Generate labels
        labels, confidence_scores = self.labeler.transform(
            cluster_probs=gmm_probs,
            anomaly_scores=anomaly_scores
        )
        
        return labels, confidence_scores
