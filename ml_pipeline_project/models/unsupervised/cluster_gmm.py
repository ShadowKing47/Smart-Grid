"""Gaussian Mixture Model clustering implementation."""
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.base import BaseEstimator, ClusterMixin

class GMMClusterer(BaseEstimator, ClusterMixin):
    """
    Gaussian Mixture Model based clustering with automatic component selection.
    
    Parameters:
    -----------
    max_components : int, default=10
        Maximum number of components to try.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}, default='full'
        Type of covariance parameters to use.
    n_init : int, default=10
        Number of initializations to perform.
    random_state : int, RandomState instance, default=None
        Controls the random seed for reproducibility.
    """
    
    def __init__(self, max_components=10, covariance_type='full', n_init=10, random_state=None):
        self.max_components = max_components
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.random_state = random_state
        self.gmm_ = None
        self.best_n_components_ = None
        self.bic_scores_ = []
        
    def fit(self, X, y=None):
        """
        Fit the GMM model with automatic component selection using BIC.
        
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
        n_samples, _ = X.shape
        max_components = min(self.max_components, n_samples)
        
        # Try different numbers of components
        n_components_range = range(1, max_components + 1)
        self.bic_scores_ = []
        
        for n_components in n_components_range:
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type=self.covariance_type,
                n_init=self.n_init,
                random_state=self.random_state
            )
            gmm.fit(X)
            self.bic_scores_.append(gmm.bic(X))
        
        # Select best number of components based on BIC
        self.best_n_components_ = n_components_range[np.argmin(self.bic_scores_)]
        
        # Fit final model with best number of components
        self.gmm_ = GaussianMixture(
            n_components=self.best_n_components_,
            covariance_type=self.covariance_type,
            n_init=self.n_init,
            random_state=self.random_state
        )
        self.gmm_.fit(X)
        
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for X.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Data to predict.
            
        Returns:
        --------
        labels : ndarray of shape (n_samples,)
            Cluster labels.
        """
        return self.gmm_.predict(X)
    
    def predict_proba(self, X):
        """
        Predict posterior probability for each cluster.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Data to predict.
            
        Returns:
        --------
        probabilities : ndarray of shape (n_samples, n_components)
            Probability of each cluster for each sample.
        """
        return self.gmm_.predict_proba(X)
    
    def score_samples(self, X):
        """
        Compute the log-likelihood of each sample under the model.
        
        Parameters:
        -----------
        X : array-like of shape (n_samples, n_features)
            Data to score.
            
        Returns:
        --------
        log_prob : ndarray of shape (n_samples,)
            Log-likelihood of each data point.
        """
        return self.gmm_.score_samples(X)
    
    def get_bic_scores(self):
        """
        Get BIC scores for different numbers of components.
        
        Returns:
        --------
        n_components_range : list
            List of number of components tried.
        bic_scores : list
            BIC scores for each number of components.
        """
        return list(range(1, len(self.bic_scores_) + 1)), self.bic_scores_
