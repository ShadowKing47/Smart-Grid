"""HDBSCAN clustering implementation."""
import numpy as np
import hdbscan
from sklearn.base import BaseEstimator, ClusterMixin

class HDBSCANClusterer(BaseEstimator, ClusterMixin):
    """
    HDBSCAN clustering with automatic parameter selection.
    
    Parameters:
    -----------
    min_cluster_size : int, default=5
        The minimum size of clusters.
    min_samples : int or None, default=None
        The number of samples in a neighborhood for a point to be considered a core point.
    cluster_selection_epsilon : float, default=0.0
        A distance threshold. Clusters below this value will be merged.
    metric : str, default='euclidean'
        The metric to use for distance computation.
    prediction_data : bool, default=True
        Whether to generate prediction data for out-of-sample prediction.
    """
    
    def __init__(self, min_cluster_size=5, min_samples=None, 
                 cluster_selection_epsilon=0.0, metric='euclidean',
                 prediction_data=True):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.metric = metric
        self.prediction_data = prediction_data
        self.hdbscan_ = None
        self.labels_ = None
        self.probabilities_ = None
        
    def fit(self, X, y=None):
        """
        Fit the HDBSCAN model to the data.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : Ignored
            Not used, present for API consistency.
            
        Returns:
        --------
        self : object
            Fitted estimator.
        """
        self.hdbscan_ = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            metric=self.metric,
            prediction_data=self.prediction_data
        )
        
        self.hdbscan_.fit(X)
        self.labels_ = self.hdbscan_.labels_
        self.probabilities_ = self.hdbscan_.probabilities_
        
        return self
    
    def fit_predict(self, X, y=None):
        """
        Fit the model and predict cluster labels.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Data to cluster.
        y : Ignored
            Not used, present for API consistency.
            
        Returns:
        --------
        labels : ndarray of shape (n_samples,)
            Cluster labels. -1 indicates noise points.
        """
        self.fit(X)
        return self.labels_
    
    def predict(self, X):
        """
        Predict cluster labels for new data points.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            New data to predict.
            
        Returns:
        --------
        labels : ndarray of shape (n_samples,)
            Predicted cluster labels. -1 indicates noise points.
        """
        if self.hdbscan_ is None:
            raise ValueError("Model not fitted. Call 'fit' first.")
            
        if not hasattr(self.hdbscan_, 'prediction_data_'):
            raise ValueError("Prediction data not available. Set prediction_data=True during initialization.")
            
        return hdbscan.approximate_predict(self.hdbscan_, X)[0]
    
    def predict_proba(self, X):
        """
        Predict cluster membership probabilities for new data points.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            New data to predict.
            
        Returns:
        --------
        probabilities : ndarray of shape (n_samples, n_clusters)
            Probability of cluster membership for each sample.
        """
        if self.hdbscan_ is None:
            raise ValueError("Model not fitted. Call 'fit' first.")
            
        if not hasattr(self.hdbscan_, 'prediction_data_'):
            raise ValueError("Prediction data not available. Set prediction_data=True during initialization.")
            
        return hdbscan.membership_vector(self.hdbscan_, X)
    
    def get_cluster_strengths(self):
        """
        Get the relative strength of each cluster.
        
        Returns:
        --------
        cluster_strengths : dict
            Dictionary mapping cluster labels to their relative strength.
        """
        if self.hdbscan_ is None:
            raise ValueError("Model not fitted. Call 'fit' first.")
            
        return {label: strength for label, strength in 
                zip(self.hdbscan_.labels_, self.hdbscan_.probabilities_)}
    
    def get_noise_points(self):
        """
        Get the indices of noise points (assigned to cluster -1).
        
        Returns:
        --------
        noise_indices : ndarray
            Indices of noise points in the training data.
        """
        if self.labels_ is None:
            raise ValueError("Model not fitted. Call 'fit' first.")
            
        return np.where(self.labels_ == -1)[0]
