"""Hybrid labeling module for combining clustering and anomaly detection results."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class HybridLabeler(BaseEstimator, TransformerMixin):
    """
    Hybrid labeling system that combines clustering and anomaly detection results
    to assign labels with confidence scores.
    
    Parameters:
    -----------
    min_confidence : float, default=0.7
        Minimum confidence threshold to assign a cluster label.
        Points with confidence below this will be marked as 'uncertain'.
    noise_label : int, default=-1
        Label to assign to noise points.
    uncertain_label : int, default=-2
        Label to assign to uncertain points.
    """
    
    def __init__(self, min_confidence=0.7, noise_label=-1, uncertain_label=-2):
        self.min_confidence = min_confidence
        self.noise_label = noise_label
        self.uncertain_label = uncertain_label
        self.n_clusters_ = None
        self.labels_ = None
        self.confidence_scores_ = None
        
    def fit(self, cluster_probs, anomaly_scores=None, cluster_labels=None):
        """
        Fit the hybrid labeler to the clustering and anomaly detection results.
        
        Parameters:
        -----------
        cluster_probs : array-like of shape (n_samples, n_clusters)
            Probability of each sample belonging to each cluster.
        anomaly_scores : array-like of shape (n_samples,), optional
            Anomaly scores for each sample. Higher scores indicate more anomalous.
        cluster_labels : array-like of shape (n_samples,), optional
            Hard cluster assignments. If not provided, will be computed from cluster_probs.
            
        Returns:
        --------
        self : object
            Fitted estimator.
        """
        self.n_clusters_ = cluster_probs.shape[1]
        
        # If cluster labels not provided, get them from cluster probabilities
        if cluster_labels is None:
            cluster_labels = np.argmax(cluster_probs, axis=1)
        
        # Get confidence scores (maximum probability)
        confidence_scores = np.max(cluster_probs, axis=1)
        
        # Initialize labels
        labels = cluster_labels.copy()
        
        # Mark uncertain points
        uncertain_mask = confidence_scores < self.min_confidence
        labels[uncertain_mask] = self.uncertain_label
        
        # If anomaly scores are provided, mark anomalies as noise
        if anomaly_scores is not None:
            # Normalize anomaly scores to [0, 1]
            if np.max(anomaly_scores) > 0:
                norm_anomaly_scores = anomaly_scores / np.max(anomaly_scores)
            else:
                norm_anomaly_scores = np.zeros_like(anomaly_scores)
                
            # Adjust confidence scores based on anomaly scores
            confidence_scores = confidence_scores * (1 - norm_anomaly_scores)
            
            # Mark points with high anomaly scores as noise
            anomaly_mask = norm_anomaly_scores > (1 - self.min_confidence)
            labels[anomaly_mask] = self.noise_label
        
        self.labels_ = labels
        self.confidence_scores_ = confidence_scores
        
        return self
    
    def transform(self, cluster_probs, anomaly_scores=None):
        """
        Transform clustering and anomaly detection results into hybrid labels.
        
        Parameters:
        -----------
        cluster_probs : array-like of shape (n_samples, n_clusters)
            Probability of each sample belonging to each cluster.
        anomaly_scores : array-like of shape (n_samples,), optional
            Anomaly scores for each sample.
            
        Returns:
        --------
        labels : ndarray of shape (n_samples,)
            Hybrid labels combining cluster assignments and anomaly detection.
        """
        check_is_fitted(self, ['n_clusters_'])
        
        # Get cluster labels from probabilities
        cluster_labels = np.argmax(cluster_probs, axis=1)
        
        # Get confidence scores (maximum probability)
        confidence_scores = np.max(cluster_probs, axis=1)
        
        # Initialize labels
        labels = cluster_labels.copy()
        
        # Mark uncertain points
        uncertain_mask = confidence_scores < self.min_confidence
        labels[uncertain_mask] = self.uncertain_label
        
        # If anomaly scores are provided, mark anomalies as noise
        if anomaly_scores is not None:
            # Normalize anomaly scores to [0, 1]
            if np.max(anomaly_scores) > 0:
                norm_anomaly_scores = anomaly_scores / np.max(anomaly_scores)
            else:
                norm_anomaly_scores = np.zeros_like(anomaly_scores)
                
            # Adjust confidence scores based on anomaly scores
            confidence_scores = confidence_scores * (1 - norm_anomaly_scores)
            
            # Mark points with high anomaly scores as noise
            anomaly_mask = norm_anomaly_scores > (1 - self.min_confidence)
            labels[anomaly_mask] = self.noise_label
        
        return labels, confidence_scores
    
    def fit_transform(self, cluster_probs, anomaly_scores=None, cluster_labels=None):
        """
        Fit the labeler and return the transformed labels.
        
        Parameters:
        -----------
        cluster_probs : array-like of shape (n_samples, n_clusters)
            Probability of each sample belonging to each cluster.
        anomaly_scores : array-like of shape (n_samples,), optional
            Anomaly scores for each sample.
        cluster_labels : array-like of shape (n_samples,), optional
            Hard cluster assignments. If not provided, will be computed from cluster_probs.
            
        Returns:
        --------
        labels : ndarray of shape (n_samples,)
            Hybrid labels combining cluster assignments and anomaly detection.
        confidence_scores : ndarray of shape (n_samples,)
            Confidence scores for the assigned labels.
        """
        self.fit(cluster_probs, anomaly_scores, cluster_labels)
        return self.labels_, self.confidence_scores_
    
    def get_label_stats(self):
        """
        Get statistics about the assigned labels.
        
        Returns:
        --------
        stats : dict
            Dictionary containing label statistics.
        """
        check_is_fitted(self, ['labels_', 'confidence_scores_'])
        
        unique_labels, counts = np.unique(self.labels_, return_counts=True)
        n_total = len(self.labels_)
        
        stats = {
            'n_clusters': len(unique_labels) - (self.noise_label in unique_labels) - 
                         (self.uncertain_label in unique_labels),
            'n_noise': np.sum(self.labels_ == self.noise_label) if self.noise_label in unique_labels else 0,
            'n_uncertain': np.sum(self.labels_ == self.uncertain_label) if self.uncertain_label in unique_labels else 0,
            'avg_confidence': np.mean(self.confidence_scores_[~np.isin(self.labels_, [self.noise_label, self.uncertain_label])]) 
                            if n_total > 0 else 0,
            'label_distribution': {str(label): (count, count/n_total) 
                                 for label, count in zip(unique_labels, counts)}
        }
        
        return stats