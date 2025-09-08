from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ClusterLabel:
    """Data class to store cluster label information."""
    label: int
    confidence: float
    source: str
    is_anomaly: bool = False
    anomaly_score: Optional[float] = None

class HybridLabeler:
    """
    A class for combining multiple clustering and anomaly detection results
    to generate robust labels with confidence scores.
    """
    
    def __init__(self, anomaly_weight: float = 0.7, min_confidence: float = 0.5):
        """
        Initialize the HybridLabeler.
        
        Args:
            anomaly_weight: Weight given to anomaly scores when combining with cluster confidences
            min_confidence: Minimum confidence threshold for a label to be considered valid
        """
        self.anomaly_weight = anomaly_weight
        self.min_confidence = min_confidence
        self.label_mapping_ = None
        self.is_fitted_ = False
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0, 1] range."""
        if len(scores) == 0:
            return scores
        if np.max(scores) == np.min(scores):
            return np.ones_like(scores)
        return (scores - np.min(scores)) / (np.max(scores) - np.min(scores))
    
    def _combine_cluster_results(
        self, 
        cluster_results: Dict[str, Dict[str, np.ndarray]]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Combine results from multiple clustering algorithms.
        
        Args:
            cluster_results: Dictionary of clustering results from different models
            
        Returns:
            Tuple of (combined_labels, combined_confidences, model_weights)
        """
        n_samples = None
        model_weights = {}
        all_labels = []
        all_confidences = []
        
        # Process each model's results
        for model_name, result in cluster_results.items():
            if 'labels' not in result or 'probabilities' not in result:
                continue
                
            labels = result['labels']
            probs = result['probabilities']
            
            if n_samples is None:
                n_samples = len(labels)
            
            # For models that provide probability per class, get max probability
            if len(probs.shape) > 1:
                confidences = np.max(probs, axis=1)
                # Normalize confidences to [0, 1]
                confidences = self._normalize_scores(confidences)
            else:
                confidences = self._normalize_scores(probs)
            
            # Store results
            all_labels.append(labels)
            all_confidences.append(confidences)
            model_weights[model_name] = 1.0  # Equal weight for now
        
        if not all_labels:
            return np.array([]), np.array([]), {}
        
        # Stack all results
        all_labels = np.column_stack(all_labels)
        all_confidences = np.column_stack(all_confidences)
        
        # Combine labels using weighted voting
        combined_labels = np.zeros(n_samples, dtype=int)
        combined_confidences = np.zeros(n_samples)
        
        for i in range(n_samples):
            # Get unique labels and their total confidence
            label_confidence = {}
            for j, label in enumerate(all_labels[i]):
                if label == -1:  # Skip noise points
                    continue
                if label not in label_confidence:
                    label_confidence[label] = 0.0
                label_confidence[label] += all_confidences[i, j] * model_weights[list(model_weights.keys())[j]]
            
            if label_confidence:
                # Get label with highest total confidence
                best_label = max(label_confidence.items(), key=lambda x: x[1])[0]
                combined_labels[i] = best_label
                combined_confidences[i] = label_confidence[best_label] / sum(model_weights.values())
            else:
                combined_labels[i] = -1  # Mark as noise
                combined_confidences[i] = 0.0
        
        return combined_labels, combined_confidences, model_weights
    
    def _incorporate_anomaly_scores(
        self,
        combined_confidences: np.ndarray,
        anomaly_scores: Optional[Dict[str, np.ndarray]] = None
    ) -> np.ndarray:
        """
        Incorporate anomaly scores into the confidence scores.
        
        Args:
            combined_confidences: Confidence scores from clustering
            anomaly_scores: Dictionary of anomaly scores from different models
            
        Returns:
            Updated confidence scores incorporating anomaly information
        """
        if not anomaly_scores or len(anomaly_scores) == 0:
            return combined_confidences
        
        # Combine anomaly scores (take maximum across models)
        combined_anomaly_scores = np.zeros_like(combined_confidences)
        for scores in anomaly_scores.values():
            if 'anomaly_scores' in scores:
                normalized_scores = self._normalize_scores(scores['anomaly_scores'])
                combined_anomaly_scores = np.maximum(combined_anomaly_scores, normalized_scores)
        
        # Combine with cluster confidences
        updated_confidences = (
            (1 - self.anomaly_weight) * combined_confidences +
            self.anomaly_weight * (1 - combined_anomaly_scores)
        )
        
        return updated_confidences
    
    def _identify_border_points(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        confidences: np.ndarray
    ) -> np.ndarray:
        """
        Identify border points based on confidence scores.
        
        Args:
            X: Input features (n_samples, n_features)
            labels: Cluster labels
            confidences: Confidence scores for each point
            
        Returns:
            Boolean array indicating border points
        """
        if len(np.unique(labels)) <= 1:
            return np.zeros_like(labels, dtype=bool)
        
        # Scale features for distance calculation
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Calculate pairwise distances within each cluster
        border_points = np.zeros_like(labels, dtype=bool)
        
        for label in np.unique(labels):
            if label == -1:  # Skip noise
                continue
                
            # Get points in this cluster
            cluster_mask = (labels == label)
            cluster_points = X_scaled[cluster_mask]
            cluster_confidences = confidences[cluster_mask]
            
            if len(cluster_points) < 2:
                continue
            
            # Calculate distance to k nearest neighbors
            from sklearn.neighbors import NearestNeighbors
            n_neighbors = min(5, len(cluster_points) - 1)
            nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(cluster_points)
            distances, indices = nbrs.kneighbors(cluster_points)
            
            # Average distance to k nearest neighbors
            avg_distances = np.mean(distances[:, 1:], axis=1)
            
            # Identify points with high average distance to neighbors or low confidence
            dist_threshold = np.percentile(avg_distances, 75)
            conf_threshold = np.percentile(cluster_confidences, 25)
            
            is_border = (avg_distances > dist_threshold) | (cluster_confidences < conf_threshold)
            
            # Update border points
            border_points[np.where(cluster_mask)[0][is_border]] = True
        
        return border_points
    
    def fit_predict(
        self,
        X: np.ndarray,
        cluster_results: Dict[str, Dict[str, np.ndarray]],
        anomaly_scores: Optional[Dict[str, np.ndarray]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit the labeler and predict labels with confidence scores.
        
        Args:
            X: Input features (n_samples, n_features)
            cluster_results: Dictionary of clustering results from different models
            anomaly_scores: Dictionary of anomaly detection results from different models
            
        Returns:
            Tuple of (labels, confidences, is_border)
        """
        # Combine clustering results
        combined_labels, combined_confidences, _ = self._combine_cluster_results(cluster_results)
        
        if len(combined_labels) == 0:
            return np.array([]), np.array([]), np.array([])
        
        # Update confidences with anomaly information
        updated_confidences = self._incorporate_anomaly_scores(combined_confidences, anomaly_scores)
        
        # Identify border points
        is_border = self._identify_border_points(X, combined_labels, updated_confidences)
        
        # Create final labels with confidence scores
        final_labels = np.where(
            updated_confidences >= self.min_confidence,
            combined_labels,
            -2  # Special label for low confidence points
        )
        
        # Store label mapping
        self.label_mapping_ = {
            i: ClusterLabel(
                label=i,
                confidence=float(np.median(updated_confidences[final_labels == i])),
                source='hybrid',
                is_anomaly=False
            ) for i in np.unique(final_labels) if i >= 0
        }
        
        # Mark points with low confidence as noise
        noise_mask = (final_labels == -2)
        if np.any(noise_mask):
            final_labels[noise_mask] = -1  # Mark as noise
            updated_confidences[noise_mask] = 0.0
        
        self.is_fitted_ = True
        
        return final_labels, updated_confidences, is_border
    
    def get_label_descriptions(self) -> Dict[int, Dict[str, Union[float, str, bool, None]]]:
        """
        Get descriptions for each label.
        
        Returns:
            Dictionary mapping label IDs to their descriptions
        """
        if not self.is_fitted_ or self.label_mapping_ is None:
            return {}
            
        return {
            label: {
                'confidence': label_info.confidence,
                'source': label_info.source,
                'is_anomaly': label_info.is_anomaly,
                'anomaly_score': label_info.anomaly_score
            }
            for label, label_info in self.label_mapping_.items()
        }
