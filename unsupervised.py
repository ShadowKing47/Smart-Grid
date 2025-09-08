from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import hdbscan
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from config import UnsupervisedConfig

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UnsupervisedModel:
    """
    A class for unsupervised learning tasks including clustering and anomaly detection.
    """
    
    def __init__(self, config: Optional[UnsupervisedConfig] = None):
        """
        Initialize the UnsupervisedModel with optional configuration.
        
        Args:
            config: Unsupervised learning configuration. If None, default values will be used.
        """
        self.config = config if config is not None else UnsupervisedConfig()
        self.models = {}
        self.labels_ = None
        self.probabilities_ = None
        self.anomaly_scores_ = None
        
    def fit_gmm(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Fit a Gaussian Mixture Model to the data.
        
        Args:
            X: Input features (n_samples, n_features)
            
        Returns:
            Dictionary containing model, labels, and metrics
        """
        if not self.config.use_gmm:
            return {}
            
        logger.info("Fitting Gaussian Mixture Model...")
        
        # Determine optimal number of components using BIC
        n_components_range = range(
            self.config.n_components_range[0],
            min(self.config.n_components_range[1] + 1, X.shape[0] // 2)
        )
        
        best_gmm = None
        best_bic = np.infty
        best_n_components = 1
        
        for n_components in n_components_range:
            if n_components >= X.shape[0]:
                continue
                
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type='full',
                random_state=42,
                n_init=3
            )
            gmm.fit(X)
            
            bic = gmm.bic(X)
            if bic < best_bic:
                best_bic = bic
                best_gmm = gmm
                best_n_components = n_components
        
        if best_gmm is None:
            logger.warning("Could not fit GMM with any number of components")
            return {}
            
        # Get predictions and probabilities
        labels = best_gmm.predict(X)
        probabilities = best_gmm.predict_proba(X)
        
        # Calculate metrics
        metrics = {
            'n_components': best_n_components,
            'bic': best_bic,
            'log_likelihood': best_gmm.lower_bound_,
            'silhouette': silhouette_score(X, labels) if len(np.unique(labels)) > 1 else -1
        }
        
        self.models['gmm'] = best_gmm
        
        return {
            'model': best_gmm,
            'labels': labels,
            'probabilities': probabilities,
            'metrics': metrics
        }
    
    def fit_hdbscan(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Fit HDBSCAN clustering to the data.
        
        Args:
            X: Input features (n_samples, n_features)
            
        Returns:
            Dictionary containing model, labels, and metrics
        """
        if not self.config.use_hdbscan:
            return {}
            
        logger.info("Fitting HDBSCAN...")
        
        # Initialize HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.config.min_cluster_size,
            min_samples=1,
            cluster_selection_epsilon=0.5,
            prediction_data=True
        )
        
        # Fit the model
        clusterer.fit(X)
        
        # Get labels and probabilities
        labels = clusterer.labels_
        probabilities = hdbscan.all_points_membership_vectors(clusterer)
        
        # Calculate metrics (only if we have more than one cluster)
        metrics = {
            'n_clusters': len(np.unique(labels[labels != -1])),
            'n_noise': np.sum(labels == -1)
        }
        
        if metrics['n_clusters'] > 1:
            metrics['silhouette'] = silhouette_score(X[labels != -1], labels[labels != -1]) \
                if len(np.unique(labels[labels != -1])) > 1 else -1
            metrics['calinski_harabasz'] = calinski_harabasz_score(X[labels != -1], labels[labels != -1]) \
                if len(np.unique(labels[labels != -1])) > 1 else -1
            metrics['davies_bouldin'] = davies_bouldin_score(X[labels != -1], labels[labels != -1]) \
                if len(np.unique(labels[labels != -1])) > 1 else -1
        
        self.models['hdbscan'] = clusterer
        
        return {
            'model': clusterer,
            'labels': labels,
            'probabilities': probabilities,
            'metrics': metrics
        }
    
    def fit_isolation_forest(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Fit Isolation Forest for anomaly detection.
        
        Args:
            X: Input features (n_samples, n_features)
            
        Returns:
            Dictionary containing model, anomaly scores, and predictions
        """
        if not self.config.use_isolation_forest:
            return {}
            
        logger.info("Fitting Isolation Forest...")
        
        # Initialize and fit the model
        clf = IsolationForest(
            contamination=self.config.contamination,
            random_state=42,
            n_estimators=100,
            n_jobs=-1
        )
        
        # Fit the model and get predictions
        anomaly_scores = -clf.decision_function(X)  # Lower is more anomalous
        predictions = clf.predict(X)
        
        # Convert predictions to binary (0 = inlier, 1 = outlier)
        predictions = (predictions == -1).astype(int)
        
        self.models['isolation_forest'] = clf
        
        return {
            'model': clf,
            'anomaly_scores': anomaly_scores,
            'predictions': predictions
        }
    
    def fit(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Fit all specified unsupervised models to the data.
        
        Args:
            X: Input features (n_samples, n_features)
            
        Returns:
            Dictionary containing all models, labels, and metrics
        """
        results = {}
        
        # Fit GMM if enabled
        if self.config.use_gmm:
            results['gmm'] = self.fit_gmm(X)
        
        # Fit HDBSCAN if enabled
        if self.config.use_hdbscan:
            results['hdbscan'] = self.fit_hdbscan(X)
        
        # Fit Isolation Forest if enabled
        if self.config.use_isolation_forest:
            results['isolation_forest'] = self.fit_isolation_forest(X)
        
        # Combine results
        self.combine_results(X, results)
        
        return results
    
    def combine_results(self, X: np.ndarray, results: Dict[str, Any]) -> None:
        """
        Combine results from different models to create a unified view.
        
        Args:
            X: Input features (n_samples, n_features)
            results: Dictionary containing results from all models
        """
        n_samples = X.shape[0]
        
        # Initialize combined labels and probabilities
        self.labels_ = np.zeros(n_samples, dtype=int)
        self.probabilities_ = np.zeros(n_samples)
        self.anomaly_scores_ = np.zeros(n_samples)
        
        # Combine clustering results
        clustering_models = ['gmm', 'hdbscan']
        for model_name in clustering_models:
            if model_name in results and 'labels' in results[model_name]:
                self.labels_ += results[model_name]['labels']
                
                # For probabilities, take the maximum probability across all models
                if 'probabilities' in results[model_name]:
                    probs = results[model_name]['probabilities']
                    if len(probs.shape) > 1:  # If we have probability per class
                        probs = np.max(probs, axis=1)
                    self.probabilities_ = np.maximum(self.probabilities_, probs)
        
        # Normalize combined labels
        if len(results) > 0:
            self.labels_ = self.labels_ % (np.max(self.labels_) + 1) if len(self.labels_) > 0 else self.labels_
        
        # Combine anomaly scores
        if 'isolation_forest' in results:
            self.anomaly_scores_ = results['isolation_forest']['anomaly_scores']
    
    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Make predictions using all fitted models.
        
        Args:
            X: Input features (n_samples, n_features)
            
        Returns:
            Dictionary containing predictions from all models
        """
        results = {}
        
        # Make predictions with each model
        if 'gmm' in self.models:
            gmm = self.models['gmm']
            results['gmm'] = {
                'labels': gmm.predict(X),
                'probabilities': gmm.predict_proba(X)
            }
        
        if 'hdbscan' in self.models:
            hdbscan_model = self.models['hdbscan']
            labels, strengths = hdbscan.approximate_predict(hdbscan_model, X)
            results['hdbscan'] = {
                'labels': labels,
                'probabilities': strengths
            }
        
        if 'isolation_forest' in self.models:
            clf = self.models['isolation_forest']
            anomaly_scores = -clf.decision_function(X)
            predictions = (clf.predict(X) == -1).astype(int)
            results['isolation_forest'] = {
                'anomaly_scores': anomaly_scores,
                'predictions': predictions
            }
        
        return results
